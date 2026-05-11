"""
OPM Kalman — Offline Analysis & Tuning
=======================================
Load a kalman_log.npz file and plot:
  1. Background field estimate over time (per sensor RMS)
  2. Coil command history
  3. Innovation sequence (should be white noise if filter is tuned well)
  4. Covariance / uncertainty evolution

Also includes a parameter sweep utility to find better Q/R values
from recorded data without needing to re-run the system.

Usage:
    python analyse_log.py kalman_log.npz
    python analyse_log.py kalman_log.npz --sweep
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path


def load_log(path: str) -> dict:
    data = np.load(path)
    return {k: data[k] for k in data.files}


def plot_summary(d: dict) -> None:
    t  = d['t'] - d['t'][0]       # relative time [s]
    z  = d['z']                    # (N, m)  measurements
    x  = d['x']                    # (N, m)  state estimates
    u  = d['u']                    # (N, p)  coil commands

    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharex=True)

    # --- Panel 1: residual background field ---
    ax = axes[0]
    rms_z = np.sqrt(np.mean(z**2, axis=1))
    rms_x = np.sqrt(np.mean(x**2, axis=1))
    ax.plot(t, rms_z, label='Measured sensor load RMS (z)', alpha=0.7)
    ax.plot(t, rms_x, label='Kalman estimate RMS (x̂)', lw=2)
    ax.set_ylabel('Field [nT]')
    ax.set_title('Background field load on OPM internal coils')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # --- Panel 2: coil commands ---
    ax = axes[1]
    for j in range(u.shape[1]):
        ax.plot(t, u[:, j], label=f'Coil ch {j+1}', alpha=0.8)
    ax.set_ylabel('Commanded field [nT]')
    ax.set_title('ZEROFIELD coil commands')
    ax.legend(fontsize=7, ncol=4)
    ax.grid(True, alpha=0.3)

    # --- Panel 3: innovation (z - Hx̂) should be white ---
    ax = axes[2]
    innovation = z - x             # H_obs = I, so innovation = z - x̂
    inno_rms = np.sqrt(np.mean(innovation**2, axis=1))
    ax.plot(t, inno_rms, color='darkorange')
    ax.set_ylabel('Innovation RMS [nT]')
    ax.set_xlabel('Time [s]')
    ax.set_title('Innovation sequence (should be ~flat and small if well-tuned)')
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('kalman_summary.png', dpi=150)
    print("Saved kalman_summary.png")
    plt.show()


def whiteness_test(d: dict) -> None:
    """
    Normalised innovation squared (NIS) test.
    If the filter is consistent, mean(NIS) ≈ 1.0.
    NIS = innovation^T R^{-1} innovation / m
    We approximate R as the sample covariance of innovations.
    """
    z  = d['z']
    x  = d['x']
    innovation = z - x
    m = z.shape[1]
    R_est = np.cov(innovation.T)
    R_inv = np.linalg.pinv(R_est)
    nis = np.array([inn @ R_inv @ inn / m for inn in innovation])
    print(f"\nNIS test (should ≈ 1.0 if well-tuned):")
    print(f"  Mean NIS = {np.mean(nis):.3f}  (< 1: filter over-confident, "
          f"> 1: filter under-confident)")
    print(f"  Std  NIS = {np.std(nis):.3f}")
    print()
    if np.mean(nis) > 2.0:
        print("  → Increase r_diag (measurement noise) OR decrease q_diag")
    elif np.mean(nis) < 0.5:
        print("  → Decrease r_diag OR increase q_diag")
    else:
        print("  → Filter appears well-tuned ✓")


def plot_spectrum(d: dict) -> None:
    """
    Power spectrum of residual field — helps identify 50 Hz contamination
    and slow drift timescales.
    """
    z = d['z']
    t = d['t']
    dt = np.median(np.diff(t))
    fs = 1.0 / dt

    rms_z = np.sqrt(np.mean(z**2, axis=1))
    N = len(rms_z)
    freq = np.fft.rfftfreq(N, d=dt)
    psd = np.abs(np.fft.rfft(rms_z - rms_z.mean()))**2 / N

    plt.figure(figsize=(10, 4))
    plt.semilogy(freq, psd)
    plt.xlabel('Frequency [Hz]')
    plt.ylabel('Power [nT²/Hz]')
    plt.title('Spectrum of residual sensor load — check for 50 Hz lines')
    plt.axvline(50, color='red', linestyle='--', alpha=0.5, label='50 Hz')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('kalman_spectrum.png', dpi=150)
    print("Saved kalman_spectrum.png")
    plt.show()


def q_r_sweep(d: dict) -> None:
    """
    Offline sweep of Q and R noise parameters.
    Replays the recorded measurement sequence z through the Kalman filter
    with different Q/R values and reports the NIS for each.
    Helps find optimal parameters without re-running the hardware.
    """
    z = d['z']
    N, m = z.shape
    p = d['u'].shape[1]

    q_values = [0.001, 0.005, 0.01, 0.05, 0.1, 0.5]
    r_values = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]

    print("\nQ/R parameter sweep (NIS; target ≈ 1.0):")
    print(f"{'Q\\R':<8}", end="")
    for r in r_values:
        print(f"  R={r:5.1f}", end="")
    print()

    best = (None, None, np.inf)
    for q in q_values:
        print(f"Q={q:<6.3f}", end="")
        for r in r_values:
            x_hat = np.zeros(m)
            P = np.eye(m) * r
            Q_mat = np.eye(m) * q
            R_mat = np.eye(m) * r
            innovations = []
            for k in range(N):
                # Predict
                P = P + Q_mat
                # Update
                S = P + R_mat
                K = P @ np.linalg.inv(S)
                innov = z[k] - x_hat
                x_hat = x_hat + K @ innov
                P = (np.eye(m) - K) @ P
                innovations.append(innov)

            inno = np.array(innovations)
            R_est = np.cov(inno.T)
            R_inv = np.linalg.pinv(R_est)
            nis_vals = [inn @ R_inv @ inn / m for inn in inno]
            nis_mean = np.mean(nis_vals)
            print(f"  {nis_mean:7.3f}", end="")
            if abs(nis_mean - 1.0) < abs(best[2] - 1.0):
                best = (q, r, nis_mean)
        print()

    print(f"\nBest: Q={best[0]}, R={best[1]} → NIS={best[2]:.3f}")
    print(f"Set these in config.yaml as q_diag: {best[0]}  r_diag: {best[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("log", nargs="?", default="kalman_log.npz")
    parser.add_argument("--sweep", action="store_true",
                        help="Run Q/R parameter sweep")
    parser.add_argument("--spectrum", action="store_true",
                        help="Plot frequency spectrum of residual")
    args = parser.parse_args()

    d = load_log(args.log)
    print(f"Loaded {args.log}: {d['z'].shape[0]} steps, "
          f"{d['z'].shape[1]} sensor-axes, {d['u'].shape[1]} coil channels")

    plot_summary(d)
    whiteness_test(d)

    if args.spectrum:
        plot_spectrum(d)
    if args.sweep:
        q_r_sweep(d)
