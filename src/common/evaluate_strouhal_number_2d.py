#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Kazuto Ando, RIKEN Center for Computational Science

"""Evaluate Strouhal number from 2D flow field *.ary snapshots."""

import glob
import os
import struct
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Physical parameters ──────────────────────────────────────────────────────
D   = 1.0        # Characteristic length (side of square cylinder)
U   = 1.0        # Free-stream velocity
dt  = 2.0e-3     # Simulation time step [s]
out_interval_steps = 125  # Steps between snapshots
dt_snap = dt * out_interval_steps  # Time between snapshots = 0.25 s

# ── Grid parameters ──────────────────────────────────────────────────────────
NX, NY, NDIM = 384, 192, 2   # width, height, components (u, v)
dx = 9.6 / NX                # = 0.025
dy = 4.8 / NY                # = 0.025

def flat_byte_offset(ix, iy, ic):
    """Byte offset of element [ix, iy, ic] in a single-snapshot float32 array."""
    return (ix * NY * NDIM + iy * NDIM + ic) * 4

# ── Monitoring points (specified as grid indices) ─────────────────────────────
# Three downstream positions in the wake to pick the cleanest signal.
# ix=NX*3//4 places the probe at 3/4 of the domain in x (far downstream);
# additional probes at 1/2 x and slight y-offset serve as cross-checks.
monitor_points = [
    ("ix=NX*3//4, iy=NY//2",        NX * 3 // 4, NY // 2),
    ("ix=NX//2,   iy=NY//2",        NX // 2,     NY // 2),
    ("ix=NX*3//4, iy=NY//2 + NY//8", NX * 3 // 4, NY // 2 + NY // 8),
]

# ── Collect sorted file list ──────────────────────────────────────────────────
dirpath = os.path.dirname(os.path.abspath(__file__))
# Run from the CUBE.2D.uv directory
files = sorted(glob.glob(os.path.join(
    '/lvs0/dne0/rccs-sdt/kazuto.ando/tools/modedecomp/flowfield/CUBE.2D.uv',
    'na_nn_*.ary'
)))
if not files:
    sys.exit("No *.ary files found.")

nfiles = len(files)
print(f"Found {nfiles} snapshots  (dt_snap = {dt_snap} s, "
      f"total ≈ {(nfiles-1)*dt_snap:.1f} s)")

# ── Extract time series efficiently (seek to exact byte) ─────────────────────
series = {label: np.empty(nfiles, dtype=np.float32)
          for label, *_ in monitor_points}

for j, fpath in enumerate(files):
    if j % 1000 == 0:
        print(f"  reading {j}/{nfiles} ...", flush=True)
    with open(fpath, 'rb') as f:
        for label, ix, iy in monitor_points:
            offset = flat_byte_offset(ix, iy, 1)   # ic=1 → v-velocity
            f.seek(offset)
            series[label][j] = struct.unpack('f', f.read(4))[0]

time = np.arange(nfiles) * dt_snap

# ── FFT analysis ─────────────────────────────────────────────────────────────
def dominant_frequency(signal, dt):
    """Return dominant frequency [Hz] via FFT (positive frequencies only)."""
    n   = len(signal)
    sig = signal - signal.mean()           # remove DC
    win = np.hanning(n)
    sp  = np.abs(np.fft.rfft(sig * win))
    freq = np.fft.rfftfreq(n, d=dt)
    # ignore DC bin
    sp[0] = 0
    return freq[np.argmax(sp)], freq, sp

# ── Zero-crossing period estimate ────────────────────────────────────────────
def zero_crossing_period(signal, time, n_ma=8):
    """Estimate period by counting upward crossings of the moving average."""
    a    = np.ones(n_ma) / n_ma
    sm   = np.convolve(signal - signal.min(), a, mode='same')
    half = (sm.max() + sm.min()) / 2
    crossings = []
    for i in range(1, len(sm)):
        if sm[i-1] < half <= sm[i]:
            # linear interpolate crossing time
            frac = (half - sm[i-1]) / (sm[i] - sm[i-1])
            crossings.append(time[i-1] + frac * (time[i] - time[i-1]))
    if len(crossings) < 2:
        return None
    periods = np.diff(crossings)
    return float(np.median(periods))

# ── Report & plot ─────────────────────────────────────────────────────────────
print("\n" + "="*60)
print(f"  D = {D}  U = {U}  (St = f*D/U)")
print("="*60)

best_label, best_f = None, None
fig, axes = plt.subplots(len(monitor_points), 2,
                         figsize=(14, 4*len(monitor_points)))

for row, (label, ix_mp, iy_mp) in enumerate(monitor_points):
    sig = series[label].astype(np.float64)
    f_fft, freq, sp = dominant_frequency(sig, dt_snap)
    St_fft = f_fft * D / U

    T_zc = zero_crossing_period(sig, time)
    if T_zc is not None:
        f_zc = 1.0 / T_zc
        St_zc = f_zc * D / U
        zc_str = f"f={f_zc:.5f} Hz  St={St_zc:.4f}"
    else:
        zc_str = "not enough crossings"

    print(f"\n  Monitor: {label}")
    print(f"    FFT:           f = {f_fft:.5f} Hz   St = {St_fft:.4f}")
    print(f"    Zero-crossing: {zc_str}")

    # Time-series plot
    ax0 = axes[row, 0]
    ax0.plot(time, sig, lw=0.5)
    ax0.set_xlabel("Time [s]")
    ax0.set_ylabel("v-velocity")
    ax0.set_title(f"v time series  ({label})")
    ax0.grid(True, alpha=0.3)

    # Spectrum plot
    ax1 = axes[row, 1]
    ax1.plot(freq, sp)
    ax1.axvline(f_fft, color='r', lw=1.5, label=f"f={f_fft:.4f} Hz  St={St_fft:.4f}")
    ax1.set_xlabel("Frequency [Hz]")
    ax1.set_ylabel("|FFT|")
    ax1.set_title(f"Power spectrum  ({label})")
    ax1.set_xlim(0, min(freq[-1], 1.0))
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Use the point with strongest relative peak (highest SNR) as best
    peak_snr = sp.max() / (sp.mean() + 1e-30)
    if best_f is None or peak_snr > best_snr:
        best_snr = peak_snr
        best_f   = f_fft
        best_St  = St_fft
        best_label = label

print("\n" + "="*60)
print(f"  Best estimate ({best_label}):")
print(f"    f  = {best_f:.5f} Hz")
print(f"    T  = {1/best_f:.3f} s")
print(f"    St = {best_St:.4f}")
print("="*60)

plt.tight_layout()
outdir = '/tmp/job-190017/tmp/claude-1008/-lvs0-dne0-rccs-sdt-kazuto-ando-tools-modedecomp-flowfield-CUBE-2D-uv/068042b8-405c-4a6a-987b-da2c62b87e39/scratchpad'
outpng = os.path.join(outdir, 'strouhal_analysis.png')
plt.savefig(outpng, dpi=120)
print(f"\nPlot saved → {outpng}")
