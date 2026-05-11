"""
OPM Kalman — Hardware Simulator
================================
Simulates the N1 OPM + ZEROFIELD system for offline testing and
tuning of the Kalman filter without physical hardware.

Simulated physics:
  - Background field: slow random walk + 50 Hz mains at 5 nT amplitude
  - ZEROFIELD coils: apply field with one-step delay and 2% noise
  - OPM sensors: measure field with white noise at 0.1 nT RMS

Usage:
    python simulate.py              # runs for 60 s, saves kalman_log.npz
    python simulate.py --plot       # also plots results
"""

import asyncio
import logging
import time
import argparse
import numpy as np

# Patch the hardware classes before importing the main module
import sys, types

# --- Fake serial module ---
class FakeSerial:
    def __init__(self, *a, **kw): pass
    def write(self, b): pass
    def close(self): pass
    is_open = True

serial_mod = types.ModuleType("serial")
serial_mod.Serial = FakeSerial
serial_mod.PARITY_NONE = "N"
serial_mod.STOPBITS_ONE = 1
tools_mod = types.ModuleType("serial.tools")
lp_mod = types.ModuleType("serial.tools.list_ports")
serial_mod.tools = tools_mod
tools_mod.list_ports = lp_mod
sys.modules["serial"] = serial_mod
sys.modules["serial.tools"] = tools_mod
sys.modules["serial.tools.list_ports"] = lp_mod

yaml_mod = types.ModuleType("yaml")
yaml_mod.safe_load = lambda f: {}
sys.modules["yaml"] = yaml_mod

from kalman_cancellation import (
    Config, KalmanFilter, ZerofieldDriver, N1StatusReader, CancellationSystem
)

logger = logging.getLogger("sim")


class SimulatedEnvironment:
    """
    Physics simulation of the MSR background field.

    State: true ambient field at each sensor-axis position [nT]
    """

    def __init__(self, n_axes: int, H: np.ndarray, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.n_axes = n_axes
        self.H = H                       # sensitivity matrix (m × p)
        # True background field
        self.b_true = self.rng.normal(0, 5.0, n_axes)   # initial offset
        self.t = 0.0
        self.dt = 1.0 / 25.0
        # Drift parameters
        self.drift_std = 0.03            # [nT/step] slow random walk
        self.mains_amp = 5.0             # [nT] 50 Hz amplitude
        self.mains_freq = 50.0           # [Hz]
        # Delayed coil buffer (one-step delay)
        self._coil_delay = np.zeros(H.shape[1])

    def step(self, u: np.ndarray) -> np.ndarray:
        """Advance physics one step, return noisy OPM BFX/BFY/BFZ [nT]."""
        # Apply last step's coil command (one step delay)
        coil_effect = self.H @ self._coil_delay
        self._coil_delay = u * (1 + self.rng.normal(0, 0.02, len(u)))  # 2% noise

        # Background drift
        self.b_true += self.rng.normal(0, self.drift_std, self.n_axes)

        # 50 Hz mains (aliased to DC at 25 Hz — appears as slow modulation)
        mains = self.mains_amp * np.sin(2 * np.pi * self.mains_freq * self.t)
        # All axes get same mains pickup (simplification)
        self.b_true += mains * 0.01    # 1% mains residual after passive shielding

        self.t += self.dt

        # What the OPM internal coil sees = b_true + coil_effect
        # With Field Zero ON, OPM reports BFX/BFY/BFZ = ambient at sensor cell
        # (the internal coil has nulled it, so BFX/BFY/BFZ = what it nulled = ambient)
        observed = self.b_true + coil_effect

        # Measurement noise (OPM noise floor)
        observed += self.rng.normal(0, 0.1, self.n_axes)
        return observed


class SimCancellationSystem:
    """Kalman system with simulated hardware."""

    def __init__(self, cfg: Config, H: np.ndarray):
        self.cfg = cfg
        self.H = H
        self.kf = KalmanFilter(cfg, H)
        m = H.shape[0]
        self.env = SimulatedEnvironment(m, H)
        # Logging
        self.log_z, self.log_x, self.log_u, self.log_t = [], [], [], []

    def run(self, n_steps: int = 1500) -> None:
        p = self.H.shape[1]
        u = np.zeros(p)

        print(f"Simulating {n_steps} steps ({n_steps/25:.0f} s) ...")
        for k in range(n_steps):
            t0 = time.monotonic()

            # Simulated OPM measurement
            z = self.env.step(u)

            # Kalman filter
            self.kf.predict(u)
            self.kf.update(z)
            u = self.kf.compute_control()

            # Log
            self.log_t.append(self.env.t)
            self.log_z.append(z.copy())
            self.log_x.append(self.kf.x_hat.copy())
            self.log_u.append(u.copy())

            if k % 250 == 0:
                rms = np.sqrt(np.mean(z**2))
                print(f"  Step {k:5d}: residual_rms={rms:.3f} nT, "
                      f"max_coil={np.max(np.abs(u)):.1f} nT")

        np.savez(
            self.cfg.log_file,
            t=np.array(self.log_t),
            z=np.array(self.log_z),
            x=np.array(self.log_x),
            u=np.array(self.log_u),
        )
        print(f"Log saved to {self.cfg.log_file}")
        final_rms = np.sqrt(np.mean(np.array(self.log_z)[-100:]**2))
        print(f"Final 100-step residual RMS: {final_rms:.4f} nT")


def make_synthetic_H(n_sensors: int, n_coils: int,
                     seed: int = 7) -> np.ndarray:
    """
    Generate a plausible sensitivity matrix for testing.

    Sign convention: H[i,j] < 0 for same-axis homogeneous coupling.
    With Field Zero ON, applying +nT from ZEROFIELD coil j causes the OPM
    internal coil to reduce its output → BFX/BFY/BFZ decrease → H negative.
    The calibration routine captures this sign automatically from real hardware.

    Homogeneous coils (j=0,1,2) couple to all same-axis sensors uniformly.
    Gradient coils (j=3+) have spatially varying (position-dependent) response.
    """
    rng = np.random.default_rng(seed)
    m = n_sensors * 3
    H = np.zeros((m, n_coils))
    for j in range(min(3, n_coils)):
        # Homogeneous: negative coupling on matching axis
        for i_sensor in range(n_sensors):
            H[i_sensor * 3 + j, j] = -(0.8 + rng.normal(0, 0.05))
    for j in range(3, n_coils):
        # Gradient: spatially varying, also negative (coil reduces sensor load)
        positions = np.linspace(-0.2, 0.2, n_sensors)  # 40 cm span [m]
        for i_sensor in range(n_sensors):
            axis = (j - 3) % 3
            H[i_sensor * 3 + axis, j] = -0.3 * positions[i_sensor]
    return H


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s: %(message)s")

    parser = argparse.ArgumentParser()
    parser.add_argument("--sensors", type=int, default=32,
                        help="Number of simulated sensors (default 32)")
    parser.add_argument("--steps", type=int, default=1500,
                        help="Simulation steps at 25 Hz (default 1500 = 60 s)")
    parser.add_argument("--plot", action="store_true")
    args = parser.parse_args()

    n_sensors = args.sensors
    n_coils = 8
    H = make_synthetic_H(n_sensors, n_coils)

    cfg = Config()
    cfg.active_sensors = list(range(1, n_sensors + 1))
    cfg.triaxial_sensors = list(range(1, n_sensors + 1))
    cfg.dual_axis_sensors = []
    cfg.active_coil_channels = list(range(1, n_coils + 1))
    cfg.q_diag = 0.01
    cfg.r_diag = 1.0
    cfg.log_file = "kalman_log.npz"

    sim = SimCancellationSystem(cfg, H)
    sim.run(args.steps)

    if args.plot:
        import subprocess
        subprocess.run(["python", "analyse_log.py", "kalman_log.npz", "--spectrum"])
