"""Find the rotor's pulses in a capture, and stack revolutions on one angle axis."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

from .capture import Capture


@dataclass
class Edges:
    """Falling edges of the pulses. ``swing`` is the signal's peak-to-peak range in counts."""

    times: np.ndarray
    swing: float = 0.0

    @property
    def periods(self):
        return np.diff(self.times)

    def rpm(self, ppr=1):
        """Speed from each pulse-to-pulse interval, as (times, rpm)."""
        if len(self.times) < 2:
            return np.array([]), np.array([])
        return self.times[1:], 60.0 / (self.periods * ppr)


def find_edges(cap: Capture, *, min_swing=100.0, hysteresis=0.25) -> Edges:
    """Find falling edges using zero-phase filtering and a threshold at mid-swing.

    Below ``min_swing`` counts the capture counts as having no pulses. It needs to stay above the
    size of the Wi-Fi artifacts on the ADC (roughly 40 to 75 counts) but below the weakest real
    signal (~150 counts with a weak emitter). It matches the firmware's EST_EDGE_MIN_SWING default.
    """
    if cap.n < 32:
        return Edges(np.array([]))
    cutoff = min(0.2 * cap.fs, 800.0)
    y = sps.sosfiltfilt(sps.butter(2, cutoff, "low", fs=cap.fs, output="sos"), cap.x)
    hi, lo = np.percentile(y, [99.5, 0.2])
    swing = float(hi - lo)
    if swing < min_swing:
        return Edges(np.array([]), swing)
    mid = (hi + lo) / 2

    # Keep a crossing only if the signal has risen above the arming level since the last one.
    crossings = np.flatnonzero((y[:-1] >= mid) & (y[1:] < mid))
    armed = np.cumsum(y > mid + hysteresis * swing)
    keep, last = [], None
    for k in crossings:
        if last is None or armed[k] > armed[last]:
            keep.append(k)
            last = k
    k = np.asarray(keep, dtype=int)
    if not len(k):
        return Edges(np.array([]), swing)
    fraction = (y[k] - mid) / (y[k] - y[k + 1])  # sub-sample position of the crossing
    return Edges(cap.t[k] + fraction / cap.fs, swing)


def fold(cap: Capture, times, bins=360, max_gap=2.5):
    """Resample each pulse-to-pulse interval onto one angle axis.

    Returns (angle_deg, cycles), with one row per revolution. Intervals much longer than the median
    are skipped, because the rotor stopped or a pulse was missed.
    """
    angle = np.arange(bins) * 360.0 / bins
    times = np.asarray(times)
    if len(times) < 2:
        return angle, np.empty((0, bins))
    limit = max_gap * np.median(np.diff(times))
    rows = []
    for a, b in zip(times[:-1], times[1:]):
        if b - a <= limit:
            rows.append(np.interp(a + angle / 360.0 * (b - a), cap.t, cap.x))
    return angle, np.array(rows) if rows else np.empty((0, bins))
