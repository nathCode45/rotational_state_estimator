"""Causal simulator for tuning the FFT estimator and the LED task's response to it.

It runs a capture the way the firmware would: samples arrive in 128-sample batches, the FFT task
computes only when it is free (on a 160 MHz ESP32-C6 with no FPU, so an update takes time), and a
result reaches the LED task only once that computation has finished. Every variant here could be
built into the firmware; nothing looks at samples the firmware would not have had yet.

    ref = fft_refine.reference(cap)                 # hindsight truth, for grading only
    rec = fft_refine.simulate(cap, FftConfig())     # one row per FFT result, firmware v1 settings
    ph  = fft_refine.predict(rec, cap.n, PredConfig(), phi0=Phi0(166.3))  # LED phase at every sample
    fft_refine.score(ph, ref, t_from=2.0)

FftConfig() with no arguments is the v1 firmware (main/fft_task.cpp); PredConfig() with no
arguments is the v1 LED task (FftPredictor in main/led_task.cpp).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
import pandas as pd
from scipy import signal as sps
from scipy.interpolate import LSQUnivariateSpline

from . import causal
from .capture import Capture
from .pulses import find_edges

FS = 5000.0
BATCH = 128
CPU_HZ = 160e6
BATCH_S = BATCH / FS
INVALID = 0xFFFF

# FFT cost on the device, from kcycles in the results ring: N=1024 -> 3220k, N=2048 -> 7624k cycles.
# Soft-float radix-2, so it grows a bit faster than N log N. Fitted as a power law through both.
_K1024, _EXP = 3220.0, np.log2(7624.0 / 3220.0)
# Rough soft-float cost of one float multiply or add, from the measured FFT (about 60 cycles).
_CYC_PER_FLOP = 3220e3 / (5 * 1024 * 10)


def fft_kcycles(n: int) -> float:
    return _K1024 * (n / 1024) ** _EXP


# ---------------------------------------------------------------------------------------------
# Reference
# ---------------------------------------------------------------------------------------------
@dataclass
class Reference:
    """Rotor phase reconstructed in hindsight from all of a capture's falling edges.

    kind "spline": a cubic least-squares spline through (edge time, 360 * revolution count), with
    the widest knot spacing whose residuals are still white, so edge-timing jitter is averaged out
    while real speed changes are followed. Used when the speed changes slowly.
    kind "pchip": a monotone cubic through every edge exactly, for captures where the speed changes
    faster than any smooth fit can follow (on/off transients). Edge jitter then stays in the
    reference, but it is small next to the errors that matter there."""

    phase: np.ndarray      # deg, 0..360, NaN outside the edges
    freq: np.ndarray       # Hz
    edges: np.ndarray      # s
    kind: str
    knot_edges: int        # spline knot spacing, in edges (0 for pchip)
    jitter_us: float       # rms residual of single edges against the spline (NaN for pchip)
    jitter_deg: float
    swing: float


def _revolutions(t):
    """Revolution count at each edge. A missed edge shows as one period about twice as long as
    both neighbours; a speed change does not."""
    per = np.diff(t)
    prev = np.concatenate([[per[1]], per[:-1]])
    nxt = np.concatenate([per[1:], [per[-2]]])
    ref = np.maximum(prev, nxt)
    step = np.where(per / ref > 1.7, np.round(per / ref), 1.0)
    return 360.0 * np.concatenate([[0.0], np.cumsum(step)])


def reference(cap: Capture, kind="auto", max_ac1=0.1) -> Reference:
    from scipy.interpolate import PchipInterpolator

    e = find_edges(cap)
    t = e.times
    theta = _revolutions(t)
    tt = cap.t
    ok = (tt >= t[0]) & (tt <= t[-1])

    chosen = None
    if kind in ("auto", "spline"):
        for m in (3, 4, 6, 8, 12, 16, 24, 32, 48):
            if len(t) < 4 * m:
                break
            sp = LSQUnivariateSpline(t, theta, t[m:-m:m], k=3)
            r = theta - sp(t)
            ac1 = np.corrcoef(r[:-1], r[1:])[0, 1]
            if ac1 > max_ac1:
                break
            chosen = (m, sp, r)
    if chosen is None or (kind == "auto" and chosen[0] < 4):
        # No smooth fit leaves white residuals: the speed changes too fast for one.
        pc = PchipInterpolator(t, theta)
        phase = np.full(cap.n, np.nan)
        freq = np.full(cap.n, np.nan)
        phase[ok] = np.mod(pc(tt[ok]), 360.0)
        freq[ok] = pc.derivative()(tt[ok]) / 360.0
        return Reference(phase, freq, t, "pchip", 0, np.nan, np.nan, e.swing)
    m, sp, r = chosen
    f_e = sp.derivative()(t) / 360.0
    phase = np.full(cap.n, np.nan)
    freq = np.full(cap.n, np.nan)
    phase[ok] = np.mod(sp(tt[ok]), 360.0)
    freq[ok] = sp.derivative()(tt[ok]) / 360.0
    return Reference(phase, freq, t, "spline", m, float(np.sqrt(np.mean((r / (360 * f_e)) ** 2)) * 1e6),
                     float(np.sqrt(np.mean(r ** 2))), e.swing)


# ---------------------------------------------------------------------------------------------
# FFT estimator
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class FftConfig:
    n: int = 1024                 # FFT length, in (decimated) samples
    hop: int = 1                  # compute at most every `hop` batches
    window: str = "hann"          # hann | hamming | blackman | rect
    decim: int = 1                # average blocks of this many samples before the FFT (1 = off)
    prefilter: tuple | None = None  # ("lp", cutoff_hz, order): causal Butterworth before everything
    prefilter_comp: bool = True   # subtract the prefilter's phase at the estimated frequency
    peak: str = "max"             # max: strongest bin (v1)
                                  # hsum: strongest local peak counting its 2nd and 3rd harmonics
                                  # guard: strongest bin, unless a peak at 1/2 or 1/3 of it is >= guard_ratio
    guard_ratio: float = 0.35     # guard: magnitude ratio, sub-peak / strongest peak
    f_min: float = 2.0
    f_max: float = 200.0
    freq: str = "parabolic"       # parabolic: log-power parabola | phasediff: phase advance since last update
    phase: str = "bin"            # bin: angle of X[k] | lsfit: least-squares sine at the refined frequency
    min_peak: float = 10.0        # counts; weaker fundamentals are flagged LOW_PEAK
    revs: float | None = None     # adaptive length: choose the block size so the window holds about
                                  # this many revolutions at the last estimated speed (decim is then ignored)
    d_max: int = 16               # adaptive: largest block size; also used before the first estimate
    k_min: int = 1                # lowest bin searched; bins 0-2 hold the mean's leakage through a Hann window

    @property
    def window_s(self) -> float:
        return self.n * (self.d_max if self.revs else self.decim) / FS

    def kcycles(self) -> float:
        k = fft_kcycles(self.n)
        if self.phase == "lsfit":
            k += 15 * self.n * _CYC_PER_FLOP / 1e3       # rotation + 5 accumulations per sample
        if self.prefilter:
            k += self.prefilter[2] / 2 * 9 * BATCH * self.hop * _CYC_PER_FLOP / 1e3  # biquads on new samples
        if self.revs:
            k += self.n * self.d_max * _CYC_PER_FLOP / 1e3  # block sums over the window, worst case
        elif self.decim > 1:
            k += BATCH * self.hop * _CYC_PER_FLOP / 1e3   # one add per sample
        return k


def _window(name, n):
    if name == "rect":
        return np.ones(n)
    if name == "hann":
        return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))  # same table as the firmware
    return sps.get_window(name, n, fftbins=False)


def _prefilter(cfg: FftConfig):
    if not cfg.prefilter:
        return None
    kind, fc, order = cfg.prefilter
    return sps.butter(order, fc, {"lp": "low", "hp": "high"}[kind], fs=FS, output="sos")


def _schedule(n_batches: int, first_ready: int, hop: int, cost_s: float):
    """Which batches the FFT task computes on, and when each result is ready.

    Mirrors fft_task(): after `hop` batches it computes, but only once its queue is empty; a batch
    that arrives while it is busy is taken first, and if another one is waiting behind it, it is
    skipped in favour of the newer one."""
    out = []
    busy_until = -np.inf
    since = 0
    for j in range(n_batches):
        arrive = (j + 1) * BATCH_S
        since += 1
        if j < first_ready or since < hop:
            continue
        if arrive >= busy_until:
            start = arrive
        elif arrive + BATCH_S < busy_until:
            continue  # the next batch is already queued when this one is dequeued
        else:
            start = busy_until
        busy_until = start + cost_s
        out.append((j, busy_until))
        since = 0
    return out


def simulate(cap: Capture, cfg: FftConfig = FftConfig()) -> pd.DataFrame:
    """One row per FFT result: t_mid (s, the instant the phase refers to), t_avail (s, when the LED
    task gets it), freq_hz, phase_deg (fundamental's phase at t_mid, before phi0), amp, k, valid."""
    raw = cap.raw.astype(float)
    bad = cap.raw == INVALID
    if bad.any():  # the firmware holds the last good reading
        idx = np.where(~bad, np.arange(cap.n), 0)
        np.maximum.accumulate(idx, out=idx)
        raw = raw[idx]
    sos = _prefilter(cfg)
    if sos is not None:
        x, _ = sps.sosfilt(sos, raw, zi=sps.sosfilt_zi(sos) * raw[0])
    else:
        x = raw
    n = cfg.n
    w = _window(cfg.window, n)
    wsum = w.sum()
    shift = np.pi * np.arange(n // 2 + 1) * (n - 1) / n  # moves each bin's phase to the window middle

    n_batches = cap.n // BATCH
    first_ready = int(np.ceil(n * (1 if cfg.revs else cfg.decim) / BATCH)) - 1
    rows = []
    prev = None
    f_last = None
    for j, t_avail in _schedule(n_batches, first_ready, cfg.hop, cfg.kcycles() * 1e3 / CPU_HZ):
        end = (j + 1) * BATCH                      # samples [0, end) have arrived
        if cfg.revs:
            d = cfg.d_max if f_last is None else int(np.clip(round(cfg.revs * FS / (n * f_last)), 1, cfg.d_max))
            d = min(d, end // n)                   # at start-up, the longest window that is full
        else:
            d = cfg.decim
        if d < 1 or end < n * d:
            continue
        # Block averages of the newest n*d samples; each stands for the middle of its block.
        seg = x[end - n * d:end].reshape(n, d).mean(1)
        pos = end - n * d + np.arange(n) * d + (d - 1) / 2
        mid = 0.5 * (pos[0] + pos[-1])
        fs_d = FS / d
        k_lo = max(cfg.k_min, int(np.ceil(cfg.f_min * n / fs_d)))
        k_hi = min(int(cfg.f_max * n / fs_d), n // 2 - 2)
        seg = seg - seg.mean()
        X = np.fft.rfft(seg * w)
        P = X.real ** 2 + X.imag ** 2
        def refine(k):
            a, b, c = np.log(P[k - 1:k + 2] + 1e-12)
            den = a - 2 * b + c
            return float(np.clip(0.5 * (a - c) / den, -0.5, 0.5)) if den < 0 else 0.0

        def local_max(pos):
            # strongest bin within one bin of a (fractional) position
            i = int(round(pos))
            lo, hi = max(i - 1, k_lo), min(i + 1, len(P) - 2)
            return lo + int(np.argmax(P[lo:hi + 1])) if lo <= hi else None

        k = k_lo + int(np.argmax(P[k_lo:k_hi + 1]))
        if cfg.peak == "hsum":
            # Score each local peak by its own magnitude plus the magnitudes found near 2x and 3x its
            # refined frequency, so a fundamental between bins is not out-scored by its 2nd harmonic.
            mag = np.sqrt(P)
            floor = 0.25 ** 2 * P[k]  # a candidate must itself be a real peak, not a gap a harmonic lands in
            cand = [i for i in range(k_lo, k_hi + 1) if P[i] >= P[i - 1] and P[i] >= P[i + 1] and P[i] >= floor]
            best, k = -1.0, k
            for i in cand:
                fpos = i + refine(i)
                s = mag[i]
                for h in (2, 3):
                    j = local_max(h * fpos)
                    if j is not None and j < len(mag):
                        s += mag[j]
                if s > best:
                    best, k = s, i
        elif cfg.peak == "guard":
            # If the strongest peak has a real peak at 1/2 or 1/3 of its frequency, that is the fundamental.
            fpos = k + refine(k)
            for h in (3, 2):
                j = local_max(fpos / h)
                if j is not None and j >= k_lo and P[j] >= cfg.guard_ratio ** 2 * P[k] and P[j] >= P[j - 1] and P[j] >= P[j + 1]:
                    k = j
                    break
        delta = refine(k)
        f = (k + delta) * fs_d / n
        t_mid = mid / FS
        amp = 2 * np.sqrt(P[k]) / wsum

        if cfg.phase == "lsfit":
            # Windowed least squares fit of a*cos + b*sin at f, with time measured from the middle.
            # Unlike the FFT bin, it is not biased by the signal's own negative-frequency image,
            # which matters when the window holds only a few revolutions.
            tc = (pos - mid) / FS
            cs, sn = np.cos(2 * np.pi * f * tc), np.sin(2 * np.pi * f * tc)
            A = np.array([[np.sum(w * cs * cs), np.sum(w * cs * sn)], [np.sum(w * cs * sn), np.sum(w * sn * sn)]])
            rhs = np.array([np.sum(w * seg * cs), np.sum(w * seg * sn)])
            ca, cb = np.linalg.solve(A, rhs)
            ph = np.arctan2(-cb, ca)
            amp = float(np.hypot(ca, cb))
        else:
            ph = np.angle(X[k]) + shift[k]
            # The rfft above starts at the window's first sample; shift[k] references it to the middle.
        if sos is not None and cfg.prefilter_comp:
            _, h = sps.sosfreqz(sos, worN=[f], fs=FS)
            ph -= np.angle(h[0])
        ph_deg = np.degrees(ph) % 360

        if cfg.freq == "phasediff" and prev is not None and end - prev["end"] <= 4 * BATCH and t_mid - prev["t_mid"] > 1e-4:
            dt = t_mid - prev["t_mid"]
            expect = prev["f"] * dt * 360
            adv = expect + causal.wrap(ph_deg - prev["ph"] - expect)
            f_pd = adv / (360 * dt)
            if abs(f_pd - f) < 0.5 * fs_d / n:  # trust it only within half a bin of the coarse estimate
                f = f_pd
        prev = dict(end=end, t_mid=t_mid, f=f, ph=ph_deg)
        valid = amp >= cfg.min_peak
        if valid:
            f_last = f
        rows.append(dict(t_mid=t_mid, t_avail=t_avail, freq_hz=f, phase_deg=ph_deg, amp=amp, k=k, d=d,
                         valid=valid))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------
# LED task response
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Phi0:
    """phi0 as a function of frequency: c0 + c1 * f (deg, f in Hz). c1 = 0 is the v1 constant."""

    c0: float = 166.3
    c1: float = 0.0

    def __call__(self, f):
        return self.c0 + self.c1 * np.asarray(f)


@dataclass(frozen=True)
class PredConfig:
    mode: str = "hold"          # hold: v1, constant speed from the newest result
                                # accel: also extrapolate the speed's rate of change
                                # track: alpha-beta tracker over successive results
    accel_span_s: float = 0.15  # accel: fit df/dt over results whose t_mid lies within this span
    accel_max: float = 60.0     # accel: clamp |df/dt| (Hz/s)
    alpha: float = 0.5          # track: phase gain
    beta: float = 0.1           # track: speed gain from the phase residual
    gamma: float = 0.3          # track: speed gain from the measured frequency
    timeout_s: float = 0.25     # LED off if no result for this long (v1: max(3 periods, 250 ms))
    gate_deg: float | None = None  # blank the LED while a new result moves the phase by more than this
    gate_count: int = 3         # ... and until this many results in a row have moved it by less


def _models(rec: pd.DataFrame, cfg: PredConfig, phi0: Phi0):
    """Per result: (t_avail, t_ref, phase at t_ref (deg, phi0 removed), f at t_ref, df/dt)."""
    r = rec[rec.valid].sort_values("t_avail")
    t_av = r.t_avail.to_numpy()
    t_mid = r.t_mid.to_numpy()
    f = r.freq_hz.to_numpy()
    ph = (r.phase_deg.to_numpy() - phi0(f)) % 360
    fd = np.zeros(len(r))
    if cfg.mode == "accel":
        for i in range(len(r)):
            j = np.searchsorted(t_mid, t_mid[i] - cfg.accel_span_s)
            if i - j >= 2:
                fd[i] = np.clip(np.polyfit(t_mid[j:i + 1] - t_mid[i], f[j:i + 1], 1)[0], -cfg.accel_max, cfg.accel_max)
    elif cfg.mode == "track":
        th, fr, tl = ph[0], f[0], t_mid[0]
        out_ph, out_f = [th], [fr]
        for i in range(1, len(r)):
            dt = t_mid[i] - tl
            if dt <= 0 or dt > cfg.timeout_s:
                th, fr = ph[i], f[i]
            else:
                thp = th + 360 * fr * dt
                res = causal.wrap(ph[i] - thp)
                th = thp + cfg.alpha * res
                fr = fr + cfg.beta * res / (360 * dt) + cfg.gamma * (f[i] - fr)
            tl = t_mid[i]
            out_ph.append(th % 360)
            out_f.append(fr)
        ph, f = np.array(out_ph), np.array(out_f)
    return t_av, t_mid, ph, f, fd


def predict(rec: pd.DataFrame, n_samples: int, cfg: PredConfig = PredConfig(), phi0: Phi0 = Phi0()):
    """Phase (deg) the LED task would use at every sample, NaN where the LED would be off."""
    out = np.full(n_samples, np.nan)
    if rec.empty or not rec.valid.any():
        return out
    t_av, t_ref, ph, f, fd = _models(rec, cfg, phi0)
    t = np.arange(n_samples) / FS
    j = np.searchsorted(t_av, t, side="right") - 1
    use = j >= 0
    jj = np.clip(j, 0, None)
    use &= (t - t_av[jj]) <= np.maximum(cfg.timeout_s, 3 / np.maximum(f[jj], 1e-3))
    dt = t - t_ref[jj]
    p = ph[jj] + 360 * (f[jj] * dt + 0.5 * fd[jj] * dt * dt)
    if cfg.gate_deg is not None:
        use &= _trusted(t_av, t_ref, ph, f, fd, cfg)[jj]
    out[use] = np.mod(p[use], 360)
    return out


def _jumps(t_av, t_ref, ph, f, fd):
    dt_new = t_av[1:] - t_ref[1:]
    dt_old = t_av[1:] - t_ref[:-1]
    new = ph[1:] + 360 * (f[1:] * dt_new + 0.5 * fd[1:] * dt_new ** 2)
    old = ph[:-1] + 360 * (f[:-1] * dt_old + 0.5 * fd[:-1] * dt_old ** 2)
    return causal.wrap(new - old)


def _trusted(t_av, t_ref, ph, f, fd, cfg):
    """Per result: True once the last gate_count hand-overs each moved the phase by < gate_deg.
    The LED task can compute this itself: it is the gap between the old and new model's phase at
    the moment the new one arrives."""
    ok = np.zeros(len(t_av), dtype=bool)
    if len(t_av) < 2:
        return ok
    small = np.abs(_jumps(t_av, t_ref, ph, f, fd)) < cfg.gate_deg
    run = 0
    for i, s_ in enumerate(small, start=1):
        run = run + 1 if s_ else 0
        ok[i] = run >= cfg.gate_count
    return ok


def update_jumps(rec: pd.DataFrame, cfg: PredConfig = PredConfig(), phi0: Phi0 = Phi0()) -> np.ndarray:
    """How far the LED's phase jumps (deg) each time a new result replaces the previous one."""
    t_av, t_ref, ph, f, fd = _models(rec, cfg, phi0)
    if len(t_av) < 2:
        return np.array([])
    return _jumps(t_av, t_ref, ph, f, fd)


def edge_phase(cap: Capture, average=5) -> np.ndarray:
    """The v1 edge estimator and EdgePredictor, for comparison (from causal.py)."""
    rec = causal.run(cap)
    ph, _ = causal.realtime(rec, cap.n, "edge", average=average)
    return ph


# ---------------------------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------------------------
def phase_error(ph: np.ndarray, ref: Reference) -> np.ndarray:
    return causal.wrap(ph - ref.phase)


def score(ph: np.ndarray, ref: Reference, t_from=2.0, t_to=None, mask=None) -> dict:
    t = np.arange(len(ph)) / FS
    sel = (t >= t_from) & ~np.isnan(ref.phase)
    if t_to is not None:
        sel &= t <= t_to
    if mask is not None:
        sel &= mask
    on = sel & ~np.isnan(ph)
    e = causal.wrap(ph[on] - ref.phase[on])
    if not len(e):
        return dict(rms=np.nan, bias=np.nan, std=np.nan, p95=np.nan, max=np.nan, on=0.0)
    bias = np.degrees(np.angle(np.mean(np.exp(1j * np.radians(e)))))
    return dict(rms=float(np.sqrt(np.mean(e ** 2))), bias=float(bias),
                std=float(np.sqrt(np.mean(causal.wrap(e - bias) ** 2))),
                p95=float(np.percentile(np.abs(e), 95)), max=float(np.abs(e).max()),
                on=float(on.sum() / max(sel.sum(), 1)),
                within10=float(np.sum(np.abs(e) < 10) / max(sel.sum(), 1)),  # share of all time: LED on and within 10 deg
                wrong_on=float(np.mean(np.abs(e) > 20)))                     # share of LED-on time more than 20 deg off


# ---------------------------------------------------------------------------------------------
# Presets and calibration
# ---------------------------------------------------------------------------------------------
V1 = FftConfig()                       # main/fft_task.cpp as of v1
V1_PRED = PredConfig()                 # FftPredictor in main/led_task.cpp as of v1
V1_PHI0 = Phi0(166.3, 0.0)

# Proposed v2: 8-sample block averages (625 Hz), N = 256 (410 ms window), search from bin 3,
# harmonic-sum peak selection. LED: phi0 linear in frequency; blank on hand-over jumps > 10 deg.
V2 = FftConfig(n=256, decim=8, peak="hsum", k_min=3)
V2_PRED = PredConfig(gate_deg=10.0, gate_count=2)


def fit_phi0(caps, cfg: FftConfig = V2, pred: PredConfig = V2_PRED, linear=True, t_from=2.0) -> Phi0:
    """Calibrate phi0 = c0 + c1 * f from steady captures at two or more speeds.

    For each capture, runs the estimator with phi0 = 0 and takes the circular mean phase error
    against the reference; then fits a line through (speed, error). Use captures well apart in
    speed (e.g. 600 and 2000 rpm) at the emitter distance the device will be used at."""
    fs_, bs = [], []
    for cap in caps:
        ref = reference(cap)
        rec = simulate(cap, cfg)
        s = score(predict(rec, cap.n, replace(pred, gate_deg=None), Phi0(0.0, 0.0)), ref, t_from)
        fs_.append(float(np.median(rec.freq_hz[rec.t_mid > t_from])))
        bs.append(s["bias"])
    if linear and len(caps) >= 2:
        c1, c0 = np.polyfit(fs_, bs, 1)
        return Phi0(float(c0), float(c1))
    return Phi0(float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(bs)))))), 0.0)
