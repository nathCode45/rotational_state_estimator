"""Spectra, filters and drawing helpers used by the explorer."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal as sps

WINDOWS = ("hann", "hamming", "blackman", "flattop", "boxcar")


def minmax_decimate(t, x, buckets=1200):
    """Reduce a trace to one (min, max) pair per bucket, so narrow spikes stay visible."""
    n = len(x)
    if n <= 2 * buckets:
        return t, x
    edges = np.linspace(0, n, buckets + 1, dtype=int)
    idx = np.empty(2 * buckets, dtype=int)
    for b in range(buckets):
        seg = x[edges[b]:edges[b + 1]]
        i_min, i_max = edges[b] + np.argmin(seg), edges[b] + np.argmax(seg)
        idx[2 * b], idx[2 * b + 1] = (i_min, i_max) if i_min < i_max else (i_max, i_min)
    return t[idx], x[idx]


def spectrum(x, fs, window="hann", nfft=None, segments=1):
    """Amplitude spectrum, scaled so a sine of amplitude A reads A at its peak.

    ``segments`` averages that many half-overlapping segments. Returns (f_hz, amplitude).
    """
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    seg_len = len(x) if segments <= 1 else int(2 * len(x) / (segments + 1))
    seg_len = max(seg_len, 8)
    win = sps.get_window(window, seg_len)
    nfft = max(nfft or seg_len, seg_len)
    power = np.zeros(nfft // 2 + 1)
    count = 0
    for start in range(0, len(x) - seg_len + 1, max(seg_len // 2, 1)):
        power += np.abs(np.fft.rfft(x[start:start + seg_len] * win, nfft)) ** 2
        count += 1
    amplitude = 2 * np.sqrt(power / max(count, 1)) / win.sum()
    amplitude[0] /= 2
    return np.fft.rfftfreq(nfft, 1 / fs), amplitude


def db(amplitude, floor=1e-3):
    """Amplitude to decibels relative to one count."""
    return 20 * np.log10(np.maximum(amplitude, floor))


def spectrogram(x, fs, nfft=1024, overlap=0.75, max_cols=500):
    """Spectrogram in dB, as (t, f, S). The hop stretches to stay at or below max_cols columns."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    nfft = min(nfft, len(x))
    hop = max(int(nfft * (1 - overlap)), 1, (len(x) - nfft) // max_cols)
    f, t, s = sps.stft(x, fs, window="hann", nperseg=nfft, noverlap=nfft - hop, boundary=None,
                       padded=False, scaling="spectrum")
    return t, f, db(2 * np.abs(s))


def autocorr(x, fs, max_lag_s):
    """Normalized autocorrelation, as (lags_s, r)."""
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    r = np.fft.irfft(np.abs(np.fft.rfft(x, 2 * len(x))) ** 2)[: len(x)]
    r = r / r[0] if r[0] > 0 else r
    max_lag = min(int(max_lag_s * fs), len(x))
    return np.arange(max_lag) / fs, r[:max_lag]


def strongest_period(lags, r, min_period_s=0.002):
    """The lag of the most prominent autocorrelation peak, or None."""
    start = int(np.searchsorted(lags, min_period_s))
    if len(r) <= start + 2:
        return None
    peaks, props = sps.find_peaks(r[start:], prominence=0.1)
    if not len(peaks):
        return None
    return float(lags[start + peaks[np.argmax(props["prominences"])]])


@dataclass
class Filter:
    """A cascade of stages, each a second-order-sections array or a list of FIR coefficients."""

    fs: float
    stages: list
    label: str = "filter"

    def __mul__(self, other: "Filter") -> "Filter":
        return Filter(self.fs, self.stages + other.stages, f"{self.label}, {other.label}")

    def apply(self, x):
        """Causal filtering, as firmware would run it. Starts settled at x[0]."""
        y = np.asarray(x, dtype=float)
        for stage in self.stages:
            if stage.ndim == 2:
                y, _ = sps.sosfilt(stage, y, zi=sps.sosfilt_zi(stage) * y[0])
            else:
                y, _ = sps.lfilter(stage, [1.0], y, zi=sps.lfilter_zi(stage, [1.0]) * y[0])
        return y

    def apply_zero_phase(self, x):
        """Forward and backward filtering: no delay, but it needs the whole recording."""
        y = np.asarray(x, dtype=float)
        for stage in self.stages:
            if stage.ndim == 2:
                y = sps.sosfiltfilt(stage, y)
            else:
                y = sps.filtfilt(stage, [1.0], y, padlen=min(3 * len(stage), len(y) - 1))
        return y

    def _h(self, freqs):
        w = 2 * np.pi * np.asarray(freqs, dtype=float) / self.fs
        h = np.ones(len(w), dtype=complex)
        for stage in self.stages:
            if stage.ndim == 2:
                h = h * sps.sosfreqz(stage, worN=w)[1]
            else:
                h = h * sps.freqz(stage, [1.0], worN=w)[1]
        return h

    def response(self, n=2048):
        """Causal frequency response, as (f_hz, gain_db, group_delay_ms)."""
        f = np.linspace(self.fs / 2 / n, self.fs / 2, n)
        h = self._h(f)
        delay = -np.gradient(np.unwrap(np.angle(h)), 2 * np.pi * f)
        gain = 20 * np.log10(np.maximum(np.abs(h), 1e-9))
        # Phase jumps across a null, which would draw a huge fake spike, so blank those bins.
        null = np.zeros(n, dtype=bool)
        null[1:-1] = (gain[1:-1] < gain[:-2]) & (gain[1:-1] < gain[2:])
        delay[(gain < -60) | (np.convolve(null, np.ones(5), "same") > 0)] = np.nan
        return f, gain, delay * 1e3

    def lag_deg_at(self, f_hz):
        """Phase lag at one frequency, in degrees. Positive means the output is late."""
        f = np.linspace(f_hz / 400, f_hz, 400)  # unwrap from near DC so whole turns are counted
        return float(-np.degrees(np.unwrap(np.angle(self._h(f))))[-1])


def lowpass(fc, fs, order=2):
    return Filter(fs, [sps.butter(order, fc, "low", fs=fs, output="sos")], f"low-pass {fc:.3g} Hz, order {order}")


def highpass(fc, fs, order=2):
    return Filter(fs, [sps.butter(order, fc, "high", fs=fs, output="sos")], f"high-pass {fc:.3g} Hz")


def notch(f0, fs, q=30.0):
    return Filter(fs, [sps.tf2sos(*sps.iirnotch(f0, q, fs=fs))], f"notch {f0:.3g} Hz")


def moving_average(n, fs):
    return Filter(fs, [np.ones(int(n)) / int(n)], f"moving average {int(n)}")
