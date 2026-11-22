"""Regenerates every number and figure in REPORT.md.

    .venv\\Scripts\\python.exe lab\\reports\\fft_refinement\\make_report.py

Everything runs causally through rse_lab.fft_refine (128-sample batches, results usable only once
the FFT task has finished computing them). Writes results.json and fig_*.png next to this file.
"""
from __future__ import annotations

import json
import pathlib
import warnings
from dataclasses import replace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import uniform_filter1d

from rse_lab import capture, causal
from rse_lab import fft_refine as fr
from rse_lab.fft_refine import FftConfig as F, PredConfig as P, Phi0

warnings.filterwarnings("ignore")
OUT = pathlib.Path(__file__).resolve().parent
STEADY = {"20261109_110934": 580, "20261104_190315": 1000, "20261109_111816": 1500, "20261101_213353": 2000}
TRANSIENT = "20261104_190407"   # 945 rpm with four on/off dips
WEAK = "20261115_223959"        # 960 rpm, swing 227 counts
T_FROM = 2.0                    # skip start-up, so every window length is full

EDGE_C, V1_C, V2_C = "#3280de", "#e4602c", "#19a674"
INK, GRID = "#6f6e69", "#e6e5e1"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 1.4, "figure.dpi": 150})

caps = {n: capture.load(n) for n in [*STEADY, TRANSIENT, WEAK]}
refs = {n: fr.reference(c) for n, c in caps.items()}
edge_ph = {n: fr.edge_phase(c) for n, c in caps.items()}
results: dict = {}


def run(name, fc, pc, phi0):
    cap = caps[name]
    rec = fr.simulate(cap, fc)
    ph = fr.predict(rec, cap.n, pc, phi0)
    s = fr.score(ph, refs[name], T_FROM)
    s["jump_rms"] = float(np.sqrt(np.nanmean(fr.update_jumps(rec[rec.t_mid > T_FROM], pc, phi0) ** 2)))
    return s, ph, rec


def biases(fc, pc):
    """Per steady capture: (median speed, phase bias with phi0 = 0, scatter)."""
    out = {}
    for n in STEADY:
        s, _, rec = run(n, fc, replace(pc, gate_deg=None), Phi0(0, 0))
        out[n] = (float(np.median(rec.freq_hz[rec.t_mid > T_FROM])), s["bias"], s["std"])
    return out


def phi0_from(pts, names, linear=True):
    good = [n for n in names if pts[n][2] < 20] or list(names)  # skip captures the variant cannot track
    f = np.array([pts[n][0] for n in good])
    b = np.array([pts[n][1] for n in good])
    if linear and len(good) >= 2:
        c1, c0 = np.polyfit(f, b, 1)
        return Phi0(float(c0), float(c1))
    return Phi0(float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(b)))))), 0.0)


def evaluate(fc, pc, linear=True, fixed_phi0=None):
    """Steady captures scored with phi0 fitted on the other three (leave one out); transient and
    weak captures with phi0 fitted on all four steady ones. fixed_phi0 skips calibration (v1)."""
    pts = biases(fc, pc) if fixed_phi0 is None else None
    out = {}
    for n in STEADY:
        phi0 = fixed_phi0 or phi0_from(pts, [m for m in STEADY if m != n], linear)
        out[n] = run(n, fc, pc, phi0)[0]
    phi0_all = fixed_phi0 or phi0_from(pts, list(STEADY), linear)
    for n in (TRANSIENT, WEAK):
        out[n] = run(n, fc, pc, phi0_all)[0]
    out["phi0"] = [phi0_all.c0, phi0_all.c1]
    out["cpu_ms"] = fc.kcycles() * 1e3 / fr.CPU_HZ * 1e3
    return out


def brief(r):
    st = [r[n]["rms"] for n in STEADY]
    return dict(steady_rms=st, steady_p95=[r[n]["p95"] for n in STEADY], steady_mean=float(np.mean(st)),
                steady_worst=float(np.max(st)), trans_on=r[TRANSIENT]["on"], trans_wrong_on=r[TRANSIENT]["wrong_on"],
                trans_within10=r[TRANSIENT]["within10"], weak_on=r[WEAK]["on"], weak_wrong_on=r[WEAK]["wrong_on"],
                weak_rms=r[WEAK]["rms"], cpu_ms=r["cpu_ms"], phi0=r["phi0"],
                jump=float(np.mean([r[n]["jump_rms"] for n in STEADY])))


# --- 1. firmware parity --------------------------------------------------------------------
parity = {}
for n in ("20261109_111816", "20261109_110934"):
    cap = caps[n]
    fw = capture.load_results(cap)
    fw = fw[fw.method == "fft"].copy()
    fw["mid"] = (fw.idx - cap.meta["first_sample"] + (1024 - 1) / 2) / fr.FS
    fw = fw[fw["mid"] > 0.25]
    sim = fr.simulate(cap, fr.V1)
    sim["key"] = np.round(sim.t_mid * fr.FS * 2).astype(int)
    fw["key"] = np.round(fw["mid"] * fr.FS * 2).astype(int)
    j = fw.merge(sim, on="key", suffixes=("_fw", "_sim"))
    parity[n] = dict(firmware=len(fw), matched=len(j),
                     freq_max=float(np.abs(j.freq_hz_fw - j.freq_hz_sim).max()),
                     phase_max=float(np.abs(causal.wrap(j.phase_deg_fw - j.phase_deg_sim)).max()))
results["parity"] = parity
results["reference"] = {n: dict(kind=r.kind, knot_edges=r.knot_edges, jitter_us=r.jitter_us, jitter_deg=r.jitter_deg,
                                swing=r.swing) for n, r in refs.items()}

# --- 2. headline comparison ----------------------------------------------------------------
edge = {}
for n in caps:
    s = fr.score(edge_ph[n], refs[n], T_FROM)
    edge[n] = s
results["edge_v1"] = {n: dict(rms=s["rms"], p95=s["p95"], on=s["on"], wrong_on=s["wrong_on"], within10=s["within10"])
                      for n, s in edge.items()}
v1 = evaluate(fr.V1, fr.V1_PRED, fixed_phi0=fr.V1_PHI0)
v2 = evaluate(fr.V2, fr.V2_PRED)
results["fft_v1"], results["fft_v2"] = brief(v1), brief(v2)
results["fft_v1_full"] = {n: {k: v1[n][k] for k in ("rms", "p95", "bias", "std", "on", "wrong_on", "within10")} for n in caps}
results["fft_v2_full"] = {n: {k: v2[n][k] for k in ("rms", "p95", "bias", "std", "on", "wrong_on", "within10")} for n in caps}

# --- 3. one change at a time, from v1 to v2 ------------------------------------------------
steps = [
    ("v1: N=1024, 205 ms, strongest bin, phi0 = 166.3", fr.V1, fr.V1_PRED, dict(fixed_phi0=fr.V1_PHI0)),
    ("+ phi0 calibrated (constant)", fr.V1, fr.V1_PRED, dict(linear=False)),
    ("+ 410 ms window from 8-sample block averages, N=256", F(n=256, decim=8), fr.V1_PRED, dict(linear=False)),
    ("+ search from bin 3, harmonic-sum peak", fr.V2, fr.V1_PRED, dict(linear=False)),
    ("+ phi0 linear in speed", fr.V2, fr.V1_PRED, dict()),
    ("+ LED blanking on hand-over jumps > 10 deg (= v2)", fr.V2, fr.V2_PRED, dict()),
]
results["ablation"] = []
for label, fc, pc, kw in steps:
    b = brief(evaluate(fc, pc, **kw))
    b["label"] = label
    results["ablation"].append(b)
    print(f"{label:55s} steady {' '.join(f'{v:5.1f}' for v in b['steady_rms'])} | transient wrong-on {100*b['trans_wrong_on']:4.1f}% "
          f"on {100*b['trans_on']:3.0f}% | weak wrong-on {100*b['weak_wrong_on']:4.1f}% | {b['cpu_ms']:.1f} ms", flush=True)

# --- 4. alternatives tested and rejected (each a single change from v2) ---------------------
alts = [
    ("Hamming window", replace(fr.V2, window="hamming"), fr.V2_PRED),
    ("Blackman window", replace(fr.V2, window="blackman"), fr.V2_PRED),
    ("Strongest bin (no harmonic sum)", replace(fr.V2, peak="max"), fr.V2_PRED),
    ("Low-pass prefilter 200 Hz, phase-compensated", replace(fr.V2, prefilter=("lp", 200.0, 2)), fr.V2_PRED),
    ("Low-pass prefilter 60 Hz, phase-compensated", replace(fr.V2, prefilter=("lp", 60.0, 2)), fr.V2_PRED),
    ("High-pass prefilter 5 Hz, phase-compensated", replace(fr.V2, prefilter=("hp", 5.0, 2)), fr.V2_PRED),
    ("Least-squares sine fit for phase", replace(fr.V2, phase="lsfit"), fr.V2_PRED),
    ("Frequency from phase advance between updates", replace(fr.V2, freq="phasediff"), fr.V2_PRED),
    ("Window sized to 6 revolutions (adaptive)", replace(fr.V2, revs=6, d_max=16), fr.V2_PRED),
    ("Window sized to 8 revolutions (adaptive)", replace(fr.V2, revs=8, d_max=16), fr.V2_PRED),
    ("Extrapolate with d(speed)/dt, 0.3 s fit", fr.V2, replace(fr.V2_PRED, mode="accel", accel_span_s=0.3)),
    ("Alpha-beta tracker (0.3, 0.05, 0.1)", fr.V2, replace(fr.V2_PRED, mode="track", alpha=0.3, beta=0.05, gamma=0.1)),
    ("No LED blanking", fr.V2, fr.V1_PRED),
]
results["alternatives"] = []
for label, fc, pc in alts:
    b = brief(evaluate(fc, pc))
    b["label"] = label
    results["alternatives"].append(b)
    print(f"  alt {label:48s} steady {' '.join(f'{v:5.1f}' for v in b['steady_rms'])} | transient wrong-on {100*b['trans_wrong_on']:4.1f}% "
          f"on {100*b['trans_on']:3.0f}% | weak wrong-on {100*b['weak_wrong_on']:4.1f}% | {b['cpu_ms']:.1f} ms", flush=True)

# --- 5. window length sweep (N = 256, D varies) --------------------------------------------
cap_t, ref_t = caps[TRANSIENT], refs[TRANSIENT]
fdot = uniform_filter1d(np.gradient(np.nan_to_num(ref_t.freq, nan=np.nanmedian(ref_t.freq)), 1 / fr.FS), int(0.3 * fr.FS))
coast = (fdot < -3) & (np.arange(cap_t.n) / fr.FS > T_FROM)
sweep = []
for d in (4, 6, 8, 10, 12, 16):
    fc = replace(fr.V2, decim=d)
    r = evaluate(fc, fr.V1_PRED)
    _, ph, _ = run(TRANSIENT, fc, fr.V1_PRED, Phi0(*r["phi0"]))
    e = np.abs(fr.phase_error(ph, ref_t))[coast]
    sweep.append(dict(window_ms=256 * d / 5, steady_rms=[r[n]["rms"] for n in STEADY], coast_median=float(np.nanmedian(e))))
results["window_sweep"] = sweep
e_edge = np.abs(fr.phase_error(edge_ph[TRANSIENT], ref_t))[coast]
results["edge_coast_median"] = float(np.nanmedian(e_edge))

# --- 6. phi0 against speed -----------------------------------------------------------------
pts = biases(fr.V2, fr.V2_PRED)
results["phi0_points"] = {STEADY[n]: [v[0], v[1]] for n, v in pts.items()}
results["phi0_fit_v2"] = results["fft_v2"]["phi0"]
(OUT / "results.json").write_text(json.dumps(results, indent=1))

# --- figures -------------------------------------------------------------------------------
# A. v1 vs v2 at 580 and 1000 rpm: error over time
fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
for ax, n in zip(axes, ("20261109_110934", "20261104_190315")):
    cap = caps[n]
    t = np.arange(cap.n) / fr.FS
    sl = (t >= 4) & (t <= 8)
    _, ph1, _ = run(n, fr.V1, fr.V1_PRED, fr.V1_PHI0)
    _, ph2, _ = run(n, fr.V2, fr.V2_PRED, phi0_from(pts, [m for m in STEADY if m != n]))
    for ph, c, lab in ((edge_ph[n], EDGE_C, "edge (v1)"), (ph1, V1_C, "FFT v1"), (ph2, V2_C, "FFT v2")):
        ax.plot(t[sl], fr.phase_error(ph, refs[n])[sl], color=c, lw=1.2, label=lab)
    ax.set_ylim(-120, 120)
    ax.set_yticks([-90, 0, 90])
    ax.set_ylabel("LED phase error (deg)")
    ax.set_title(f"{STEADY[n]} rpm, steady", loc="left", fontsize=9, color=INK)
axes[0].legend(ncol=3, loc="lower right", bbox_to_anchor=(1.0, 1.0), fontsize=8)
axes[-1].set_xlabel("time in capture (s)")
fig.tight_layout()
fig.savefig(OUT / "fig_v1_vs_v2.png")
plt.close(fig)

# B. window length trade-off: two panels, one measure each
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
w = [s["window_ms"] for s in sweep]
for i, (n, rpm) in enumerate(STEADY.items()):
    # speed is ordinal: one hue, light (slow) to dark (fast)
    a1.plot(w, [s["steady_rms"][i] for s in sweep], marker="o", ms=4, color=["#9ccfbd", "#55b18f", "#1f8a62", "#0d5a3e"][i], label=f"{rpm} rpm")
a1.set_xlabel("window length (ms)")
a1.set_ylabel("steady rms error (deg)")
a1.set_ylim(0, 20)
a1.legend(fontsize=7, ncol=2)
a1.set_title("Steady speed: longer is quieter...", loc="left", fontsize=9, color=INK)
a2.plot(w, [s["coast_median"] for s in sweep], marker="o", ms=4, color=V2_C, label="FFT (v2 settings)")
a2.axhline(results["edge_coast_median"], color=EDGE_C, lw=1.2, label="edge (v1)")
a2.set_xlabel("window length (ms)")
a2.set_ylabel("median error while coasting (deg)")
a2.legend(fontsize=7)
a2.set_title("...but lags more when slowing", loc="left", fontsize=9, color=INK)
for a in (a1, a2):
    a.axvline(410, color=GRID, lw=3, zorder=0)
fig.tight_layout()
fig.savefig(OUT / "fig_window_tradeoff.png")
plt.close(fig)

# C. phi0 against speed
fig, ax = plt.subplots(figsize=(4.6, 2.8))
f_pts = np.array([v[0] for v in pts.values()])
b_pts = np.array([v[1] for v in pts.values()])
ff = np.linspace(8, 60, 50)
c0, c1 = results["phi0_fit_v2"]
ax.plot(ff, c0 + c1 * ff, color=V2_C, label=f"fit: {c0:.1f} {c1:+.3f} x f")
ax.axhline(166.3, color=V1_C, lw=1.2, label="v1 constant 166.3")
ax.plot(f_pts, b_pts, "o", color=INK, ms=6, mec="white", mew=1.5, label="measured (v2 estimator)")
for (rpm, (f, b)) in results["phi0_points"].items():
    ax.annotate(f"{rpm} rpm", (f, b), textcoords="offset points", xytext=(5, 4), fontsize=7, color=INK)
ax.axvspan(40, 60, color=GRID, alpha=0.5, lw=0)
ax.text(41, c0 + c1 * 58 - 1, "2400-3500 rpm:\nuntested", fontsize=7, color=INK)
ax.set_xlabel("rotor speed (Hz)")
ax.set_ylabel("phi0 (deg)")
ax.legend(fontsize=7, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "fig_phi0.png")
plt.close(fig)

# D. transient capture timeline
t = np.arange(cap_t.n) / fr.FS
_, ph1, _ = run(TRANSIENT, fr.V1, fr.V1_PRED, fr.V1_PHI0)
_, ph2, _ = run(TRANSIENT, fr.V2, fr.V2_PRED, Phi0(*results["fft_v2"]["phi0"]))
_, ph2n, _ = run(TRANSIENT, fr.V2, fr.V1_PRED, Phi0(*results["fft_v2"]["phi0"]))
fig, axes = plt.subplots(4, 1, figsize=(7.2, 6.0), sharex=True, gridspec_kw=dict(height_ratios=[1, 1, 1, 1]))
axes[0].plot(t, 60 * ref_t.freq, color=INK)
axes[0].set_ylabel("rpm (reference)")
for ax, ph, c, lab in ((axes[1], edge_ph[TRANSIENT], EDGE_C, "edge (v1)"), (axes[2], ph2n, V2_C, "FFT v2, no blanking"),
                       (axes[3], ph2, V2_C, "FFT v2 with blanking (gaps = LED off)")):
    ax.plot(t, fr.phase_error(ph, ref_t), color=c, lw=0.9)
    ax.set_ylim(-180, 180)
    ax.set_yticks([-180, 0, 180])
    ax.set_ylabel("error (deg)")
    ax.set_title(lab, loc="left", fontsize=8, color=INK)
axes[-1].set_xlabel("time in capture (s)")
axes[0].set_xlim(2, 20)
fig.tight_layout()
fig.savefig(OUT / "fig_transient.png")
plt.close(fig)
print("wrote", OUT)
