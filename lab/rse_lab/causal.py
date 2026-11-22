"""Causal versions of both estimators, as they run in the v1 firmware.

Both take a capture in 128-sample batches and only look at samples that have already arrived,
so what they report at any moment is what the firmware could have known then. They follow
main/edge_estimator.c and main/fft_task.cpp step by step, in double precision instead of float.

    rec = causal.run(cap)                          # every result, one row each
    phase, freq = causal.realtime(rec, cap.n, "edge")
    ref_phase, ref_freq = causal.reference(cap)    # non-causal reference, for grading only
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .capture import Capture
from .pulses import find_edges

BATCH = 128
FS = 5000.0
VALID, LOW_PEAK, BAD_SAMPLES = 1, 2, 4

# main/edge_estimator.c
_B0, _B1, _B2, _A1, _A2 = 0.14532388, 0.29064777, 0.14532388, -0.67102909, 0.25232463
_LPF_DELAY = 1.29
_HYST, _MIN_SWING, _MAX_PERIOD_S = 0.25, 100.0, 0.5  # _MIN_SWING: CONFIG_EST_EDGE_MIN_SWING
_DECAY = 1.0 / FS


class EdgeEstimator:
    """Falling edges at mid-swing, one result per edge."""

    def __init__(self):
        self.started = self.armed = self.have_edge = False
        self.z1 = self.z2 = self.hi = self.lo = self.prev_y = self.last_x = 0.0
        self.last_pos = 0.0

    def push(self, samples, first_idx):
        out = []
        for i, raw in enumerate(samples):
            if raw == 0xFFFF:
                if not self.started:
                    continue
                x = self.last_x
            else:
                x = float(raw)
                self.last_x = x
            if not self.started:
                self.z1, self.z2 = (1 - _B0) * x, (_B2 - _A2) * x
                self.hi = self.lo = self.prev_y = x
                self.started = True
                continue
            y = _B0 * x + self.z1
            self.z1 = _B1 * x - _A1 * y + self.z2
            self.z2 = _B2 * x - _A2 * y
            span = self.hi - self.lo
            self.hi = y if y > self.hi else self.hi - span * _DECAY
            self.lo = y if y < self.lo else self.lo + span * _DECAY
            swing, mid = self.hi - self.lo, 0.5 * (self.hi + self.lo)
            if swing < _MIN_SWING:
                self.armed = False
            else:
                if not self.armed and y > mid + _HYST * swing:
                    self.armed = True
                if self.armed and self.prev_y >= mid and y < mid:
                    frac = (self.prev_y - mid) / (self.prev_y - y)
                    out.append(self._emit(first_idx + i - 1 + frac - _LPF_DELAY, first_idx + i))
                    self.armed = False
            self.prev_y = y
        return out

    def _emit(self, pos, found_at):
        freq, flags = 0.0, 0
        if self.have_edge:
            period = pos - self.last_pos
            if 0 < period <= _MAX_PERIOD_S * FS:
                freq, flags = FS / period, VALID
        self.have_edge, self.last_pos = True, pos
        return {"method": "edge", "pos": pos, "freq_hz": freq, "phase_deg": 0.0, "flags": flags,
                "found_at": found_at}


class FftEstimator:
    """Frequency and phase of the fundamental over the newest n samples, one result per update.

    harmonic_guard is an experiment, not in the firmware: if the bin at half the peak's frequency
    holds at least `guard_ratio` of the peak's power, it is taken as the fundamental instead.
    """

    def __init__(self, n=1024, hop_frames=1, f_min=2.0, f_max=200.0, min_peak=10.0,
                 harmonic_guard=False, guard_ratio=0.25):
        self.n, self.hop = n, hop_frames
        self.k_lo = max(1, int(np.ceil(f_min * n / FS)))
        self.k_hi = min(int(f_max * n / FS), n // 2 - 2)
        self.min_peak, self.guard, self.guard_ratio = min_peak, harmonic_guard, guard_ratio
        self.hann = 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n) / (n - 1))
        self.ring = np.zeros(0)
        self.next_idx, self.frames = 0, 0

    def push(self, samples, first_idx):
        s = np.asarray(samples, dtype=float)
        if first_idx != self.next_idx:
            self.ring = np.zeros(0)
        self.ring = np.concatenate([self.ring, s])[-self.n:]
        self.next_idx = first_idx + len(s)
        self.frames += 1
        if len(self.ring) < self.n or self.frames % self.hop:
            return []
        return [self._update()]

    def _update(self):
        x = self.ring.copy()
        bad = x == 0xFFFF
        if bad.any():  # the firmware holds the last good value; close enough for a rare event
            x[bad] = np.median(x[~bad])
        X = np.fft.fft((x - x.mean()) * self.hann)
        p = np.abs(X) ** 2
        k = self.k_lo + int(np.argmax(p[self.k_lo:self.k_hi + 1]))
        if self.guard and k // 2 >= self.k_lo:
            h = k // 2 - 1 + int(np.argmax(p[k // 2 - 1:k // 2 + 2]))
            if p[h] >= self.guard_ratio * p[k]:
                k = h
        a, b, c = np.log(p[k - 1] + 1e-12), np.log(p[k] + 1e-12), np.log(p[k + 1] + 1e-12)
        d = a - 2 * b + c
        delta = float(np.clip(0.5 * (a - c) / d, -0.5, 0.5)) if d < 0 else 0.0
        phase = (np.angle(X[k]) + np.pi * k * (self.n - 1) / self.n) % (2 * np.pi)
        amp = 2 * np.sqrt(p[k]) / self.hann.sum()
        flags = (VALID if amp >= self.min_peak else LOW_PEAK) | (BAD_SAMPLES if bad.any() else 0)
        first = self.next_idx - self.n
        return {"method": "fft", "pos": first + (self.n - 1) / 2, "freq_hz": (k + delta) * FS / self.n,
                "phase_deg": float(np.degrees(phase)), "flags": flags, "found_at": self.next_idx,
                "bin": k, "amp": float(amp)}


def run(cap: Capture, n=1024, hop_frames=1, harmonic_guard=False) -> pd.DataFrame:
    """Feeds a capture through both estimators in 128-sample batches, as the firmware does.

    One row per result. pos = sample index the result describes (the edge, or the window's middle);
    found_at = sample index of the end of the batch it was computed from, so the firmware has it
    from then on. Indices count from the capture's first sample.
    """
    edge = EdgeEstimator()
    fft = FftEstimator(n=n, hop_frames=hop_frames, harmonic_guard=harmonic_guard)
    rows = []
    for start in range(0, cap.n - BATCH + 1, BATCH):
        batch = cap.raw[start:start + BATCH]
        for r in edge.push(batch, start):
            r["found_at"] = start + BATCH  # edges are only known once the whole batch arrives
            rows.append(r)
        rows.extend(fft.push(batch, start))
    rec = pd.DataFrame(rows)
    rec["t"] = rec["pos"] / FS
    rec["fft_n"] = n
    return rec


def realtime(rec: pd.DataFrame, n_samples: int, method: str, phi0=0.0, average=1, max_period_s=_MAX_PERIOD_S):
    """Phase (degrees) and frequency (Hz) each method would report at every sample, using only
    results already available at that sample. NaN where it has nothing usable.

    edges: phase = 360 * (now - last edge) * freq, freq = mean of the last `average` periods
           (the LED task uses 5).
    fft:   phase = window-middle phase + 360 * freq * (now - window middle) - phi0.
    """
    r = rec[rec["method"] == method].sort_values(["found_at", "pos"]).reset_index(drop=True)
    phase = np.full(n_samples, np.nan)
    freq = np.full(n_samples, np.nan)
    if r.empty:
        return phase, freq
    f = r["freq_hz"].to_numpy(dtype=float).copy()
    valid = (r["flags"].to_numpy() & VALID) > 0
    if method == "edge" and average > 1:
        period = np.where(valid, 1 / np.where(valid, f, 1), np.nan)
        run_id = np.cumsum(~valid)  # start averaging again after each invalid edge
        mean_period = pd.Series(period).groupby(run_id).transform(lambda s: s.rolling(average, min_periods=1).mean())
        f = np.where(valid, 1 / mean_period.to_numpy(), f)

    i = np.arange(n_samples)
    j = np.searchsorted(r["found_at"].to_numpy(), i, side="right") - 1
    have = j >= 0
    jj = np.clip(j, 0, None)
    use = have & valid[jj]
    dt = (i - r["pos"].to_numpy()[jj]) / FS
    if method == "edge":
        use &= dt <= max_period_s
        ph = 360 * dt * f[jj]
    else:
        ph = r["phase_deg"].to_numpy()[jj] + 360 * f[jj] * dt - phi0
    phase[use] = np.mod(ph[use], 360)
    freq[use] = f[jj][use]
    return phase, freq


def reference(cap: Capture):
    """Non-causal reference from rse_lab.pulses.find_edges: phase interpolated between the edge
    before and the edge after each sample, and that interval's frequency. For grading only."""
    edges = find_edges(cap).times * FS
    i = np.arange(cap.n)
    phase = np.full(cap.n, np.nan)
    freq = np.full(cap.n, np.nan)
    if len(edges) < 2:
        return phase, freq
    k = np.searchsorted(edges, i, side="right")
    ok = (k > 0) & (k < len(edges))
    prev, nxt = edges[np.clip(k - 1, 0, None)], edges[np.clip(k, None, len(edges) - 1)]
    ok &= (nxt - prev) < _MAX_PERIOD_S * FS
    phase[ok] = 360 * (i - prev)[ok] / (nxt - prev)[ok]
    freq[ok] = FS / (nxt - prev)[ok]
    return phase, freq


def wrap(deg):
    """Wraps degrees to -180..180."""
    return (np.asarray(deg) + 180) % 360 - 180


def fit_phi0(cap: Capture, n=1024, hop_frames=1, harmonic_guard=False) -> float:
    """phi0 for a capture: the average gap between FFT phase at each window's middle and the
    reference phase there. Fit it on one capture and use it on others, as the firmware would."""
    rec = run(cap, n=n, hop_frames=hop_frames, harmonic_guard=harmonic_guard)
    ref_phase, _ = reference(cap)
    f = rec[(rec["method"] == "fft") & ((rec["flags"] & VALID) > 0)]
    mid = np.rint(f["pos"].to_numpy()).astype(int).clip(0, cap.n - 1)
    gap = np.radians(f["phase_deg"].to_numpy() - ref_phase[mid])
    gap = gap[~np.isnan(gap)]
    return float(np.degrees(np.angle(np.mean(np.exp(1j * gap)))))
