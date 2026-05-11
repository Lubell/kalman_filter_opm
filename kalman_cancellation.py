"""
OPM-MEG Background Field Cancellation — Kalman Filter
======================================================
System:
  - Quspin N1 OPM array (mixed dual/tri-axial), TCP port 8089/8090
  - ZEROFIELD 8-channel coil system, USB-serial
  - Sensors run with Field Zero ON + Closed Loop ON

Architecture:
  - Kalman STATE:   estimated background field at each sensor axis [nT]
  - MEASUREMENT:    BFX/BFY/BFZ from OPM status port 8090 — the field
                    the internal coils are applying to maintain lock.
                    This directly reports the ambient background at each
                    sensor cell after internal nulling.
  - CONTROL INPUT:  ZEROFIELD coil DAC values → field applied [nT]
  - GOAL:           Drive internal coil load toward zero continuously,
                    keeping sensors in their optimal operating range.

Background field model:
  - Slow drift (<1 Hz):  modelled as a random walk (process noise Q)
  - 50 Hz mains:         suppressed by the ~25 Hz Kalman update rate
                         (Nyquist aliasing means 50 Hz appears as DC
                         or low-freq drift in the 25 Hz loop — handled
                         by Q tuning). For explicit notch see config.

Usage:
  python kalman_cancellation.py --config config.yaml
  python kalman_cancellation.py --calibrate-only   # measure H then exit
"""

import asyncio
import logging
import struct
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import serial
import serial.tools.list_ports
import yaml

logger = logging.getLogger("opm_kalman")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class Config:
    # Network
    n1_host: str = "192.168.1.1"          # N1 DAQ IP — update for your system
    n1_status_port: int = 8090             # BFX/BFY/BFZ live status
    n1_command_port: int = 8092            # command port

    # Serial (ZEROFIELD)
    zerofield_port: str = "/dev/ttyUSB0"  # adjust: Windows = "COM3" etc.
    zerofield_baud: int = 921600

    # Sensor array
    n_sensors: int = 64                    # total sensors in N1 system
    active_sensors: list = field(         # 1-based sensor numbers to use
        default_factory=lambda: list(range(1, 65)))
    triaxial_sensors: list = field(       # sensors that report all 3 axes
        default_factory=lambda: list(range(1, 65)))
    dual_axis_sensors: list = field(      # sensors reporting Bx, By only
        default_factory=list)

    # ZEROFIELD coil channels to use
    # Channel map: 1=By, 2=Bz, 3=Bx, 4=∂By/∂y, 5=∂Bz/∂y,
    #              6=∂Bz/∂z, 7=∂Bz/∂x, 8=∂By/∂x
    active_coil_channels: list = field(
        default_factory=lambda: [1, 2, 3, 4, 5, 6, 7, 8])

    # Maximum field each coil can produce [nT or nT/cm] — from spec Table 1
    coil_max_nT: dict = field(default_factory=lambda: {
        1: 234.1, 2: 457.4, 3: 747.5,
        4: 14.3,  5: 15.8,  6: 10.0,
        7: 46.4,  8: 28.8,
    })

    # Calibration
    calib_file: str = "sensitivity_matrix.npy"
    calib_step_fraction: float = 0.05     # perturb each coil by 5% of max
    calib_settle_s: float = 0.3           # wait after perturb before reading
    calib_n_averages: int = 10            # OPM packets to average per step

    # Kalman noise parameters (tune these first when commissioning)
    # Q: process noise — how fast does background drift? [nT²/step]
    #    Higher = Kalman trusts measurements more, faster response, noisier output
    q_diag: float = 0.01                  # per sensor-axis [nT²/step]
    # R: measurement noise — OPM BFX/BFY/BFZ readout noise [nT²]
    #    From Quspin spec: ~10 fT/√Hz → at 25 Hz bandwidth ≈ 50 fT²/Hz * 25 Hz
    #    = 1.25 pT² ≈ negligible; dominant noise is the closed-loop servo
    #    bandwidth. Start with r_diag ~1.0 nT² and tune down.
    r_diag: float = 1.0                   # per sensor-axis [nT²]

    # Control
    update_rate_hz: float = 25.0          # Kalman loop rate
    max_coil_fraction: float = 0.90       # never exceed 90% of coil max
    actuator_delay_steps: int = 1         # ZEROFIELD settles within 1 step

    # Saturation guard — warn if OPM internal coil load exceeds this [nT]
    saturation_warn_nT: float = 3.0       # CLX/CLY/CLZ reported ±0.6 DAC units
                                          # mapping to ~±4 nT; warn at 3 nT

    # Logging
    log_interval_s: float = 5.0
    save_log: bool = True
    log_file: str = "kalman_log.npz"

    @classmethod
    def from_yaml(cls, path: str) -> "Config":
        with open(path) as f:
            d = yaml.safe_load(f)
        obj = cls()
        for k, v in (d or {}).items():
            if hasattr(obj, k):
                setattr(obj, k, v)
        return obj


# ---------------------------------------------------------------------------
# ZEROFIELD coil driver
# ---------------------------------------------------------------------------

class ZerofieldDriver:
    """
    USB-serial driver for the ZEROFIELD coil system.

    Protocol (from NM26594A spec §6.2):
      5 bytes per command, little-endian:
        Byte 0:   [CMD_DESCRIPTOR(4 MSB) | CHANNEL(4 LSB)]
        Bytes 1-4: 32-bit int, little-endian command data
      SetOffset command descriptor = 0x00 (0000 in 4 MSB)
      DAC: 20-bit, MSB-aligned in the 24 MSB of the 32-bit word.
        0          → -10 V
        2**19 - 1  → +10 V  (midscale = 2**19 >> 1 = 2**18)

    Channel numbers are 0-indexed in the wire protocol (spec example
    shows channel 2 as byte value 0x02).
    """

    # DAC constants
    DAC_BITS = 20
    DAC_MID = (1 << (DAC_BITS - 1))       # zero-field midpoint = 524288
    DAC_MAX = (1 << DAC_BITS) - 1         # 1048575

    CMD_SET_OFFSET = 0x00

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._port: Optional[serial.Serial] = None
        # Track current DAC fraction per channel {ch: fraction}  (-1 to +1)
        self._current: dict[int, float] = {ch: 0.0 for ch in cfg.active_coil_channels}

    def connect(self) -> None:
        self._port = serial.Serial(
            self.cfg.zerofield_port,
            baudrate=self.cfg.zerofield_baud,
            bytesize=8,
            parity=serial.PARITY_NONE,
            stopbits=serial.STOPBITS_ONE,
            timeout=1.0,
        )
        logger.info(f"ZEROFIELD connected on {self.cfg.zerofield_port}")

    def disconnect(self) -> None:
        if self._port and self._port.is_open:
            self.reset_all()
            self._port.close()
        logger.info("ZEROFIELD disconnected")

    def _fraction_to_dac(self, fraction: float) -> int:
        """
        Convert a field fraction (-1.0 to +1.0) to a 20-bit DAC value.
        Fraction is relative to the channel's maximum field (coil_max_nT).
        -1.0 → DAC 0, 0.0 → DAC midpoint, +1.0 → DAC max.
        The spec says the 24 MSB of the 32-bit word go to the DAC, so
        we left-shift the 20-bit value by 12 to fill bits [31:12].
        """
        fraction = np.clip(fraction, -1.0, 1.0)
        dac20 = int(self.DAC_MID + fraction * (self.DAC_MID - 1))
        dac20 = np.clip(dac20, 0, self.DAC_MAX)
        return int(dac20)

    def _build_command(self, channel_1based: int, dac20: int) -> bytes:
        """
        Build the 5-byte command packet.
        channel_1based: 1–8 (converted to 0-based in the wire protocol)
        dac20: 20-bit DAC value (0 to 1048575)
        Wire format per spec: [CMD|CH] [DATA 32-bit LE, 24 MSB used]
        The 24 MSB of the 32-bit word = dac20 left-shifted by 12 bits.
        """
        ch0 = (channel_1based - 1) & 0x0F
        cmd_byte = (self.CMD_SET_OFFSET << 4) | ch0
        data32 = (dac20 << 12) & 0xFFFFFFFF
        return struct.pack("<BI", cmd_byte, data32)

    def set_channel_fraction(self, channel: int, fraction: float) -> None:
        """Set coil channel to fraction of its maximum field (-1 to +1)."""
        max_frac = self.cfg.max_coil_fraction
        fraction = np.clip(fraction, -max_frac, max_frac)
        dac = self._fraction_to_dac(fraction)
        cmd = self._build_command(channel, dac)
        self._port.write(cmd)
        self._current[channel] = fraction

    def set_channel_nT(self, channel: int, field_nT: float) -> None:
        """Set coil channel to a specific field value in nT."""
        max_nT = self.cfg.coil_max_nT[channel]
        fraction = field_nT / max_nT
        self.set_channel_fraction(channel, fraction)

    def reset_all(self) -> None:
        """Zero all active channels."""
        for ch in self.cfg.active_coil_channels:
            self.set_channel_fraction(ch, 0.0)
        logger.info("ZEROFIELD: all channels reset to zero")

    def get_current_fields_nT(self) -> dict[int, float]:
        """Return current commanded field per channel [nT]."""
        return {
            ch: self._current[ch] * self.cfg.coil_max_nT[ch]
            for ch in self.cfg.active_coil_channels
        }


# ---------------------------------------------------------------------------
# N1 OPM status reader  (port 8090 — BFX/BFY/BFZ)
# ---------------------------------------------------------------------------

class N1StatusReader:
    """
    Reads sensor status frames from Quspin N1 port 8090.
    Extracts BFX, BFY, BFZ (field applied by internal coils, in nT)
    and CLX/CLY/CLZ (fast closed-loop DAC value, ±0.6 range).

    Frame structure (from Neuro1TCP_IPConnectionInfoV1_6 §Sensor Status):
      uint32 Frame_Start ('BLCK')
      uint32 Frame_Number
      uint32 Payload_Size
      uint32 Number_of_Sensors
      uint32 Total_Bytes          (300 status strings + 300 status values)
      [Payload]
      uint32 Payload_End ('BEND')
      uint32 Checksum             (Fletcher-32)
      uint32 Frame_End ('BLCK')

    Status Values layout per sensor (within the 300-byte values block):
      ACT(u8) LLS(u8) SLS(u8) FLS(u8) TLS(u8) CNT(u8) CBS(u8) DIS(u8)
      BFX(f32) BFY(f32) BFZ(f32)
      CLX(f32) CLY(f32) CLZ(f32)
      LTC(f32) CTC(f32) CTE(f32) PDX(f32) PDZ(f32)
      CBX(f32) CBY(f32) CBZ(f32) TST(f32) STS(u32)
    Total per sensor: 8 bytes + 14×4 bytes + 4 bytes = 68 bytes
    300 bytes / 64 sensors ≈ 4.7 bytes — doesn't divide evenly, so
    the spec means 300 bytes total across all sensors for each of
    strings and values. We parse by the documented field sequence.

    NOTE: The exact byte layout within the 300-byte status values block
    is not fully specified in the API doc. The field names and types are
    listed but stride/padding is not confirmed. This implementation
    uses the most natural packed layout. If BFX/BFY/BFZ values look
    wrong during commissioning, adjust STATUS_VALUE_STRIDE below.
    """

    FRAME_MAGIC = b'BLCK'
    FRAME_END   = b'BEND'

    # Byte offsets within the per-sensor status values record
    # Based on: 8× uint8 flags, then float32 fields in listed order
    STATUS_VALUE_STRIDE = 68   # bytes per sensor (see docstring)
    OFF_BFX = 8                # bytes: skip 8 flag bytes
    OFF_BFY = 12
    OFF_BFZ = 16
    OFF_CLX = 20
    OFF_CLY = 24
    OFF_CLZ = 28

    # CLZ DAC range ±0.6 maps to approximately ±4 nT (empirical; tune)
    CL_DAC_TO_NT = 4.0 / 0.6

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._buf = b""

    async def connect(self) -> None:
        self._reader, self._writer = await asyncio.open_connection(
            self.cfg.n1_host, self.cfg.n1_status_port
        )
        logger.info(f"N1 status connected: {self.cfg.n1_host}:{self.cfg.n1_status_port}")

    async def disconnect(self) -> None:
        if self._writer:
            self._writer.close()
            await self._writer.wait_closed()

    async def read_frame(self) -> Optional[bytes]:
        """Read one complete status frame from the TCP stream."""
        while True:
            # Read until we find BLCK
            data = await self._reader.read(4096)
            if not data:
                raise ConnectionError("N1 status port disconnected")
            self._buf += data
            idx = self._buf.find(self.FRAME_MAGIC)
            if idx < 0:
                self._buf = self._buf[-4:]
                continue
            self._buf = self._buf[idx:]
            # Need at least header: 5×uint32 = 20 bytes to get payload size
            if len(self._buf) < 20:
                continue
            payload_size = struct.unpack_from("<I", self._buf, 8)[0]
            frame_len = 20 + payload_size + 16  # header + payload + tail
            if len(self._buf) < frame_len:
                continue
            frame = self._buf[:frame_len]
            self._buf = self._buf[frame_len:]
            return frame

    def parse_frame(self, frame: bytes) -> Optional[dict]:
        """
        Parse a status frame.
        Returns dict with keys 'BFX', 'BFY', 'BFZ', 'CLX', 'CLY', 'CLZ'
        each as np.ndarray of shape (n_sensors,).
        Only active sensors are returned; inactive sensors return NaN.
        """
        try:
            n_sensors = struct.unpack_from("<I", frame, 12)[0]
            payload_size = struct.unpack_from("<I", frame, 8)[0]
            payload = frame[20: 20 + payload_size]

            # Payload = 300 bytes status strings + 300 bytes status values
            # (Total_Bytes = 600 from spec)
            values_start = 300  # skip the strings block
            if len(payload) < 600:
                return None

            n = min(n_sensors, self.cfg.n_sensors)
            out = {k: np.full(n, np.nan) for k in
                   ('BFX', 'BFY', 'BFZ', 'CLX', 'CLY', 'CLZ', 'ACT', 'DIS')}

            for i in range(n):
                base = values_start + i * self.STATUS_VALUE_STRIDE
                if base + self.STATUS_VALUE_STRIDE > len(payload):
                    break
                flags = struct.unpack_from("8B", payload, base)
                out['ACT'][i] = flags[0]
                out['DIS'][i] = flags[7]
                # Only parse fields if sensor is active and not disabled
                if flags[0] and not flags[7]:
                    bfx, bfy, bfz = struct.unpack_from("<3f", payload,
                                                       base + self.OFF_BFX)
                    clx, cly, clz = struct.unpack_from("<3f", payload,
                                                       base + self.OFF_CLX)
                    out['BFX'][i] = bfx
                    out['BFY'][i] = bfy
                    out['BFZ'][i] = bfz
                    out['CLX'][i] = clx
                    out['CLY'][i] = cly
                    out['CLZ'][i] = clz
            return out
        except Exception as e:
            logger.warning(f"Frame parse error: {e}")
            return None

    async def get_measurement(self) -> Optional[np.ndarray]:
        """
        Return measurement vector z of shape (m,) where m is the total
        number of active sensor-axes.
        Layout: for each active sensor in order: [Bx, By] or [Bx, By, Bz]
        depending on sensor type.  Values are BFX/BFY/BFZ in nT.
        """
        frame = await self.read_frame()
        if frame is None:
            return None
        parsed = self.parse_frame(frame)
        if parsed is None:
            return None
        return self._pack_measurement(parsed)

    def _pack_measurement(self, parsed: dict) -> np.ndarray:
        """Pack parsed frame into measurement vector z."""
        axes = []
        for s in self.cfg.active_sensors:
            i = s - 1  # 0-based index
            if np.isnan(parsed['BFX'][i]):
                continue
            axes.append(parsed['BFX'][i])
            axes.append(parsed['BFY'][i])
            if s in self.cfg.triaxial_sensors:
                axes.append(parsed['BFZ'][i])
        return np.array(axes, dtype=np.float64)

    def measurement_dim(self) -> int:
        """Return expected measurement vector length m."""
        m = 0
        for s in self.cfg.active_sensors:
            m += 3 if s in self.cfg.triaxial_sensors else 2
        return m


# ---------------------------------------------------------------------------
# Sensitivity matrix calibration
# ---------------------------------------------------------------------------

class CalibrationRoutine:
    """
    Measures the sensitivity matrix H of shape (m, n_coils):
      H[i, j] = field change at sensor-axis i [nT] per unit field from coil j [nT]

    Procedure for each coil j:
      1. Apply +step_nT field on coil j, wait to settle
      2. Collect n_averages OPM measurement frames, average → z_plus
      3. Apply -step_nT field on coil j
      4. Collect n_averages frames, average → z_minus
      5. H[:, j] = (z_plus - z_minus) / (2 * step_nT)
      6. Reset coil j to zero

    This two-sided difference cancels any static offset drift.
    """

    def __init__(self, cfg: Config, coil: ZerofieldDriver,
                 opm: N1StatusReader):
        self.cfg = cfg
        self.coil = coil
        self.opm = opm

    async def _average_measurement(self, n: int) -> np.ndarray:
        frames = []
        for _ in range(n):
            z = await self.opm.get_measurement()
            if z is not None:
                frames.append(z)
        if not frames:
            raise RuntimeError("No OPM data received during calibration")
        return np.mean(frames, axis=0)

    async def run(self) -> np.ndarray:
        m = self.opm.measurement_dim()
        n_coils = len(self.cfg.active_coil_channels)
        H = np.zeros((m, n_coils))

        logger.info(f"Starting calibration: {n_coils} coils × {m} sensor-axes")
        self.coil.reset_all()
        await asyncio.sleep(self.cfg.calib_settle_s)

        for j, ch in enumerate(self.cfg.active_coil_channels):
            step_nT = self.cfg.calib_step_fraction * self.cfg.coil_max_nT[ch]
            logger.info(f"  Coil {ch}: step ±{step_nT:.1f} nT")

            # Positive step
            self.coil.set_channel_nT(ch, +step_nT)
            await asyncio.sleep(self.cfg.calib_settle_s)
            z_plus = await self._average_measurement(self.cfg.calib_n_averages)

            # Negative step
            self.coil.set_channel_nT(ch, -step_nT)
            await asyncio.sleep(self.cfg.calib_settle_s)
            z_minus = await self._average_measurement(self.cfg.calib_n_averages)

            # Reset
            self.coil.set_channel_nT(ch, 0.0)
            await asyncio.sleep(self.cfg.calib_settle_s * 0.5)

            col = (z_plus - z_minus) / (2.0 * step_nT)

            # Sanity check: at least some sensors should respond
            if np.max(np.abs(col)) < 1e-6:
                logger.warning(f"  Coil {ch}: near-zero response — check wiring!")
            H[:, j] = col
            logger.info(f"  Coil {ch}: max response {np.max(np.abs(col)):.4f} nT/nT")

        np.save(self.cfg.calib_file, H)
        logger.info(f"Sensitivity matrix saved to {self.cfg.calib_file} "
                    f"shape={H.shape}")
        return H


# ---------------------------------------------------------------------------
# Kalman filter
# ---------------------------------------------------------------------------

class KalmanFilter:
    """
    Linear Kalman filter for ambient background field estimation and
    ZEROFIELD coil control.

    State:   x ∈ R^m   — estimated background field at each sensor-axis [nT]
    Control: u ∈ R^p   — ZEROFIELD coil fields [nT], one per active channel

    State transition:
        x_{k+1} = F x_k + B u_k + w_k,   w_k ~ N(0, Q)

    F = I  (background field drifts as a random walk)
    B = -H (coil fields subtract from the background measured by sensors)
          H is the sensitivity matrix (m × p), calibrated at startup.
          Negative because ZEROFIELD cancels field → reduces sensor load.

    Measurement:
        z_k = x_k + v_k,   v_k ~ N(0, R)
        H_obs = I  (we directly observe the state via OPM BFX/BFY/BFZ)

    Control law:
        u_k = K_c * x̂_k
        K_c chosen as pseudo-inverse of H, scaled to drive x̂ → 0
        with rate α per step (0 < α ≤ 1, default 0.5 = ~50% correction/step)

    Notes on the -H sign convention:
        When we apply +1 nT from coil j, sensors see the ZEROFIELD field
        added on top of the background. Since Field Zero is ON, the OPM
        internal coil *reduces* its output by 1 nT to compensate.
        So BFX/BFY/BFZ (which reflect internal coil load) decrease.
        Therefore H[i,j] from calibration is already negative for most
        axes. B = +H in the state equation (sign absorbed in calibration).
    """

    def __init__(self, cfg: Config, H: np.ndarray):
        self.cfg = cfg
        self.H = H                   # sensitivity matrix (m × p)
        m, p = H.shape
        self.m = m                   # measurement / state dimension
        self.p = p                   # control dimension (coil channels)

        # State estimate and covariance
        self.x_hat = np.zeros(m)
        self.P = np.eye(m) * cfg.r_diag  # initialise with measurement noise

        # System matrices
        self.F = np.eye(m)           # identity: background is a random walk
        self.B = H                   # control input matrix

        # Noise covariances
        self.Q = np.eye(m) * cfg.q_diag   # process noise
        self.R = np.eye(m) * cfg.r_diag   # measurement noise
        self.H_obs = np.eye(m)             # observation matrix (direct state obs)

        # Control gain: pseudo-inverse of H, damped for stability.
        # We want H @ u ≈ -alpha * x_hat  (coils reduce the estimated background)
        # Therefore u = -alpha * pinv(H) @ x_hat
        # α = correction rate per step; 0.5 corrects 50% of estimated error per step.
        # NOTE: the negative sign is critical — without it the filter is unstable.
        # H[i,j] is negative for same-axis homogeneous coils (applying +nT from
        # ZEROFIELD causes OPM BFX/BFY/BFZ to DECREASE since the internal coil
        # offloads). K_c absorbs this sign correctly via -alpha * pinv(H).
        alpha = 0.5
        self.K_c = -alpha * np.linalg.pinv(H)  # (p × m)

        # Coil field limits [nT]
        self._u_max = np.array(
            [cfg.max_coil_fraction * cfg.coil_max_nT[ch]
             for ch in cfg.active_coil_channels]
        )

        logger.info(f"Kalman filter initialised: state_dim={m}, control_dim={p}")
        logger.info(f"  Q_diag={cfg.q_diag:.4f}, R_diag={cfg.r_diag:.4f}")
        rank = np.linalg.matrix_rank(H)
        logger.info(f"  Sensitivity matrix rank={rank}/{min(m, p)}")
        if rank < p:
            logger.warning("  H is rank-deficient — some coil channels may be "
                           "unobservable. Consider using fewer channels.")

    def predict(self, u: np.ndarray) -> None:
        """Kalman predict step given control u [nT per coil channel]."""
        self.x_hat = self.F @ self.x_hat + self.B @ u
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        """Kalman update step given measurement z [nT per sensor-axis]."""
        S = self.H_obs @ self.P @ self.H_obs.T + self.R
        K = self.P @ self.H_obs.T @ np.linalg.inv(S)   # Kalman gain (m × m)
        innovation = z - self.H_obs @ self.x_hat
        self.x_hat = self.x_hat + K @ innovation
        self.P = (np.eye(self.m) - K @ self.H_obs) @ self.P
        return innovation

    def compute_control(self) -> np.ndarray:
        """
        Compute coil command u [nT] to drive x̂ → 0.
        Clamps to coil field limits.
        """
        u = self.K_c @ self.x_hat
        u = np.clip(u, -self._u_max, self._u_max)
        return u

    @property
    def residual_rms(self) -> float:
        """RMS of current state estimate — proxy for remaining background [nT]."""
        return float(np.sqrt(np.mean(self.x_hat ** 2)))


# ---------------------------------------------------------------------------
# Main cancellation loop
# ---------------------------------------------------------------------------

class CancellationSystem:
    """Orchestrates OPM reading, Kalman filtering and coil driving."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.coil = ZerofieldDriver(cfg)
        self.opm = N1StatusReader(cfg)
        self.kf: Optional[KalmanFilter] = None
        self._running = False
        self._log_z = []
        self._log_x = []
        self._log_u = []
        self._log_t = []

    async def setup(self, H: Optional[np.ndarray] = None) -> None:
        """Connect hardware and load or measure sensitivity matrix."""
        self.coil.connect()
        await self.opm.connect()

        if H is not None:
            logger.info("Using provided sensitivity matrix")
        elif Path(self.cfg.calib_file).exists():
            H = np.load(self.cfg.calib_file)
            logger.info(f"Loaded sensitivity matrix from {self.cfg.calib_file}")
        else:
            logger.info("No calibration file found — running calibration routine")
            calib = CalibrationRoutine(self.cfg, self.coil, self.opm)
            H = await calib.run()

        # Validate dimensions
        m_expected = self.opm.measurement_dim()
        if H.shape[0] != m_expected:
            raise ValueError(
                f"Sensitivity matrix row count {H.shape[0]} does not match "
                f"expected measurement dimension {m_expected}. "
                f"Check active_sensors and triaxial_sensors in config, or "
                f"re-run calibration."
            )
        if H.shape[1] != len(self.cfg.active_coil_channels):
            raise ValueError(
                f"Sensitivity matrix column count {H.shape[1]} does not match "
                f"number of active coil channels {len(self.cfg.active_coil_channels)}."
            )

        self.kf = KalmanFilter(self.cfg, H)

    async def run(self) -> None:
        """Main Kalman loop at ~25 Hz."""
        if self.kf is None:
            raise RuntimeError("Call setup() before run()")

        self._running = True
        dt = 1.0 / self.cfg.update_rate_hz
        u = np.zeros(len(self.cfg.active_coil_channels))  # initial control
        last_log = time.monotonic()
        step = 0

        logger.info("Kalman cancellation loop started")
        try:
            while self._running:
                t0 = time.monotonic()

                # 1. Predict (with last control)
                self.kf.predict(u)

                # 2. Read OPM measurement
                z = await self.opm.get_measurement()
                if z is None or len(z) != self.kf.m:
                    logger.warning("Bad or missing OPM frame — skipping update")
                    await asyncio.sleep(dt)
                    continue

                # 3. Kalman update
                innovation = self.kf.update(z)

                # 4. Compute and apply control
                u = self.kf.compute_control()
                for j, ch in enumerate(self.cfg.active_coil_channels):
                    self.coil.set_channel_nT(ch, float(u[j]))

                # 5. Saturation check
                self._check_saturation(z, step)

                # 6. Logging
                now = time.monotonic()
                self._log_t.append(now)
                self._log_z.append(z.copy())
                self._log_x.append(self.kf.x_hat.copy())
                self._log_u.append(u.copy())

                if now - last_log >= self.cfg.log_interval_s:
                    logger.info(
                        f"Step {step:6d} | "
                        f"residual_rms={self.kf.residual_rms:.3f} nT | "
                        f"innovation_rms={np.sqrt(np.mean(innovation**2)):.3f} nT | "
                        f"max_coil={np.max(np.abs(u)):.1f} nT"
                    )
                    last_log = now

                step += 1
                elapsed = time.monotonic() - t0
                await asyncio.sleep(max(0.0, dt - elapsed))

        except asyncio.CancelledError:
            pass
        finally:
            logger.info("Stopping — resetting coils")
            self.coil.reset_all()
            if self.cfg.save_log and self._log_t:
                self._save_log()

    def stop(self) -> None:
        self._running = False

    def _check_saturation(self, z: np.ndarray, step: int) -> None:
        """Warn if any sensor-axis load is near saturation."""
        rms = np.sqrt(np.mean(z ** 2))
        if rms > self.cfg.saturation_warn_nT:
            logger.warning(
                f"Step {step}: mean sensor load {rms:.2f} nT exceeds "
                f"saturation_warn_nT={self.cfg.saturation_warn_nT:.1f} nT. "
                f"ZEROFIELD may not be keeping up. Check coil field limits "
                f"or reduce alpha in KalmanFilter.compute_control()."
            )

    def _save_log(self) -> None:
        np.savez(
            self.cfg.log_file,
            t=np.array(self._log_t),
            z=np.array(self._log_z),
            x=np.array(self._log_x),
            u=np.array(self._log_u),
        )
        logger.info(f"Log saved to {self.cfg.log_file}")

    async def teardown(self) -> None:
        await self.opm.disconnect()
        self.coil.disconnect()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

async def main(config_path: Optional[str] = None,
               calibrate_only: bool = False) -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    cfg = Config.from_yaml(config_path) if config_path else Config()
    system = CancellationSystem(cfg)

    try:
        await system.setup()
        if calibrate_only:
            logger.info("Calibration complete. Exiting (--calibrate-only mode).")
            return
        await system.run()
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    finally:
        system.stop()
        await system.teardown()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="OPM Kalman field cancellation")
    parser.add_argument("--config", default=None, help="Path to config.yaml")
    parser.add_argument("--calibrate-only", action="store_true",
                        help="Run calibration only, then exit")
    args = parser.parse_args()
    asyncio.run(main(args.config, args.calibrate_only))
