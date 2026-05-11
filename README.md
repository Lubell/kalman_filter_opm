# OPM-MEG Background Field Cancellation — Kalman Filter

Real-time Kalman filter for the ZEROFIELD 8-channel coil system driven by
Quspin N1 OPM sensor readings. Replaces (and improves on) the iterative
least-squares approach with a principled state estimator that handles drift,
measurement noise, and coil coupling simultaneously.

---

## Files

| File | Purpose |
|------|---------|
| `kalman_cancellation.py` | Main implementation — all hardware drivers + Kalman |
| `config.yaml` | All tunable parameters — edit this for your system |
| `analyse_log.py` | Offline analysis, NIS tuning test, Q/R sweep |
| `simulate.py` | Hardware-free simulator for testing and tuning |

---

## Architecture

```
N1 OPM (port 8090, ~25 Hz)
  BFX / BFY / BFZ  ──────────────────────────────────────┐
  (field applied by internal coils = ambient background)  │
                                                          ▼
                                                   Kalman Update
                                                          │
                                                   Kalman Predict ◄── u[k-1]
                                                          │
                                                     State x̂[k]
                                                     (background estimate)
                                                          │
                                                   Control Law
                                                     u = K_c · x̂
                                                          │
                                                          ▼
ZEROFIELD (USB-serial)  ◄──────────────────────  SetOffset commands
8 channels: Bx, By, Bz + 5 gradients
```

**Why BFX/BFY/BFZ and not the raw port 8089 signal?**

With Field Zero + Closed Loop ON, each OPM's internal coils are continuously
nulling the ambient field at the sensor cell. The `BFX/BFY/BFZ` fields
in the status port report *how much field the internal coil is applying* —
which is exactly equal to the ambient background at that sensor location.
This is a direct, clean measurement of what we want to cancel, separated from
the neural MEG signal which is too fast and too small to appear in the servo
bandwidth. The raw port 8089 data carries the neural + noise; we deliberately
do not use it for the background estimation loop.

---

## Getting Started

### 1. Install dependencies

```bash
pip install numpy pyserial pyyaml matplotlib
```

### 2. Test offline (no hardware)

```bash
python simulate.py --sensors 32 --steps 1500 --plot
python analyse_log.py kalman_log.npz --sweep --spectrum
```

This validates the Kalman logic and gives you a first estimate of Q/R values
appropriate for your system before connecting hardware.

### 3. Configure

Edit `config.yaml`:
- Set `n1_host` to your N1 DAQ IP address
- Set `zerofield_port` to your USB-serial port
- Set `active_sensors` to the sensor numbers mounted in your helmet
- Set `triaxial_sensors` vs `dual_axis_sensors` for your specific sensors
- Start with `active_coil_channels: [1, 2, 3]` (homogeneous only) and add
  gradients (4–8) once the basic loop is working

### 4. Run calibration (no participant in helmet)

```bash
python kalman_cancellation.py --config config.yaml --calibrate-only
```

This will:
1. Connect to N1 and ZEROFIELD
2. Step each active coil channel by ±5% of its maximum field
3. Record the OPM BFX/BFY/BFZ response at each sensor
4. Save `sensitivity_matrix.npy` for future sessions

Inspect the output — each coil should show a measurable response on nearby
sensors. If any coil shows near-zero response, check the channel wiring.

### 5. Run the full cancellation loop

```bash
python kalman_cancellation.py --config config.yaml
```

Put the participant in. The filter will track and cancel the background
continuously at 25 Hz. Press Ctrl+C to stop cleanly (coils reset to zero).

---

## Tuning the Kalman Filter

The two key parameters are `q_diag` and `r_diag` in `config.yaml`.

### Quick intuition

| Symptom | Likely cause | Fix |
|---------|-------------|-----|
| Coil commands are noisy/jittery | q_diag too high | Decrease q_diag |
| Slow to respond to drift | q_diag too low | Increase q_diag |
| Filter ignores measurements | r_diag too high | Decrease r_diag |
| Filter is jumpy | r_diag too low | Increase r_diag |

### NIS test (quantitative)

After a session, run:
```bash
python analyse_log.py kalman_log.npz
```

The **Normalised Innovation Squared (NIS)** test reports:
- `Mean NIS ≈ 1.0` → filter is well-tuned
- `Mean NIS > 2.0` → increase `r_diag` or decrease `q_diag`
- `Mean NIS < 0.5` → decrease `r_diag` or increase `q_diag`

### Q/R sweep (automated)

```bash
python analyse_log.py kalman_log.npz --sweep
```

Replays the recorded data through a grid of Q/R values and prints the NIS
for each combination. The optimal pair is printed at the end.

### 50 Hz contamination

```bash
python analyse_log.py kalman_log.npz --spectrum
```

If you see a 50 Hz spike in the residual spectrum:
- The 25 Hz Kalman loop aliases 50 Hz to 0 Hz — it appears as a slow drift
  and the filter *should* cancel it via the random-walk model
- If it persists, slightly increase `q_diag` to make the filter more
  responsive to fast-varying drift
- For explicit 50 Hz rejection, add a notch pre-filter on the z vector
  before the Kalman update (not included by default as it adds latency)

---

## Known Uncertainties / Things to Verify

### 1. Status payload byte layout (`N1StatusReader.STATUS_VALUE_STRIDE`)

The N1 API document lists the status field names and types but does not
explicitly state the per-sensor record stride or any padding. The
implementation uses 68 bytes/sensor (8 flags + 15×4-byte floats/uint32).
**Verify this is correct** by printing raw BFX/BFY/BFZ values during initial
testing and cross-checking with the N1 GUI readout.

If values look wrong, adjust `STATUS_VALUE_STRIDE` and `OFF_BFX/Y/Z`
in `N1StatusReader`.

### 2. CLX/CLY/CLZ DAC-to-nT conversion (`CL_DAC_TO_NT`)

The API doc says CLX/CLY/CLZ range is ±0.6 DAC units. The saturation
warning uses an approximate conversion of 4 nT / 0.6 DAC units. This
should be calibrated against your known applied fields.

### 3. OPM data units (port 8089 vs 8090)

We use port 8090 (BFX/BFY/BFZ in nT). The raw data on port 8089 is in
float32 but the unit is not confirmed in the API doc. We deliberately
do not use port 8089 for the Kalman loop — but note this if you want
to extend the system to use raw signal data for anything else.

### 4. Sensitivity matrix sign convention

With Field Zero ON, applying +X nT from a ZEROFIELD coil reduces the
OPM internal coil load (BFX decreases). The calibration routine measures
this directly, so the sign is captured in H automatically. However, if
you observe that the Kalman filter is *amplifying* the background instead
of cancelling it, negate H: `H = -np.load('sensitivity_matrix.npy')`.

### 5. Gradient coil units

Gradient channels (4–8) are specified in nT/cm in the ZEROFIELD docs.
The sensitivity matrix captures their effect in nT at each sensor, so
units are consistent. However the `coil_max_nT` config values for gradient
channels are in nT/cm — the maximum field at a sensor depends on its
position within the 40 cm target sphere. The calibration measurement
handles this correctly, but be aware the limits are approximate for
sensors at different positions.

---

## Extending the System

- **Add more sensor axes**: update `active_sensors`, `triaxial_sensors`
  in config, delete `sensitivity_matrix.npy`, re-run `--calibrate-only`
- **Online H re-estimation**: replace the static H with a joint Kalman
  that also estimates H as part of the state (adaptive Kalman / dual
  estimation) — useful if sensor positions change between sessions
- **Augmented state for 50 Hz**: add sine/cosine components at 50 Hz to
  the state vector (harmonic Kalman) for explicit mains rejection without
  aliasing assumptions
- **IMU coupling**: if the participant moves, add head-position data to
  modulate H online — requires position tracking (e.g. from FieldLine
  or similar OPM position monitoring)
