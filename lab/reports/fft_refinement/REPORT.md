# FFT estimator refinement: plan for firmware v2

All numbers and figures come from `make_report.py` in this folder (it writes `results.json`). The
simulator is `lab/rse_lab/fft_refine.py`. No C/C++ has been changed yet; this is the plan.

## Summary

The v1 FFT estimator had four independent faults. Each has a cheap fix, and together they bring the
FFT LED from tens of degrees of error to a few degrees at steady speed, at about a fifth of the CPU.

| Steady-speed LED phase error, rms (p95), deg | 580 rpm | 1000 rpm | 1500 rpm | 2000 rpm | CPU per update |
|---|---|---|---|---|---|
| Edge, v1 (for reference) | 3.6 (6.3) | 0.7 (1.7) | 0.4 (0.7) | 1.5 (2.7) | ~0 |
| FFT v1 | 57.3 (93.5) | 25.4 (56.5) | 3.3 (6.3) | 19.0 (27.9) | 20.1 ms |
| **FFT v2 (proposed)** | **1.3 (2.1)** | **6.1 (13.1)** | **3.7 (5.3)** | **6.4 (11.5)** | **~3.6 ms** |

FFT v2's `phi0` was calibrated on the other three captures and tested on the one in the column
(leave-one-out), so these numbers do not grade a capture with a calibration fitted to itself.

| Harder conditions | Edge v1 | FFT v1 | FFT v2 |
|---|---|---|---|
| On/off transients (`190407`): LED lit | 100% | 100% | 67% |
| ... share of lit time more than 20° off | 32.7% | 43.9% | **12.5%** |
| Weak signal, swing 227 (`223959`): LED lit | 100% | 100% | 94.5% |
| ... share of lit time more than 20° off | 1.0% | 2.7% | **0.4%** |

The edge estimator is still more accurate at steady speed, at every speed tested. Even at its best,
the FFT also can't follow fast speed changes; v2's answer is to turn the LED off rather than show a
wrong image. Both points matter for the hypothesis (see the last section).

## How the tuning was done

- **Causal and firmware-faithful.** `fft_refine.simulate()` feeds each capture in 128-sample batches.
  It runs the FFT only when the FFT task would be free, using the measured cost of 3220k cycles at
  N=1024 and 7624k at N=2048, scaled as N^1.24 at 160 MHz. A result reaches the LED only once it has
  been computed. `predict()` then reproduces `FftPredictor` and the LED's carry-forward.
- **Parity check.** With v1 settings, the simulator reproduces every firmware FFT record in captures
  `111816` and `110934`: 611 of 611, frequency within 5×10⁻⁵ Hz, phase within 0.0005°.
- **Reference (truth, in hindsight).** A spline through all edges, with knots as wide as possible
  while residuals stay white (every 8–48 edges), so edge jitter (35–90 µs) is averaged out. The
  2000 rpm capture needed knots every 4 edges, because the drill's speed really wobbles there. The
  on/off capture uses a curve passing through every edge instead, because no smooth fit can follow a
  spin-up that takes one revolution.
- **Captures.** Tuning used the four you named: steady 580, 1000, 1500 and 2000 rpm. Two more were
  held out for robustness checks: `190407` (945 rpm with four on/off dips: coast-downs up to
  12 Hz/s, spin-ups up to 49 Hz/s) and `223959` (960 rpm, swing 227 counts).
- **Metric.** The phase the LED would use at every sample, against the reference, in degrees, from
  2 s into each capture. On the harder captures I also report how often the LED is lit, and how much
  of that lit time it is more than 20° off. For a POV display, a wrong image is worse than a dark one.

## What was wrong with v1

1. **Too few revolutions per window at low speed.** 1024 samples is 205 ms, only 2 revolutions at
   580 rpm. The fundamental sits at bin 2, where the Hann window's main lobe overlaps the signal's own
   mirror image at negative frequency. The frequency estimate then swings between 8.4 and 11.3 Hz
   depending on where the rotor is in its turn. Carried forward about 135 ms, that is ±90° (top panel
   of `fig_v1_vs_v2.png`). Your "struggle at 580 rpm" note was this.
2. **The 2nd harmonic sometimes wins.** The pulse is narrow (about 22% duty), so its 2nd harmonic is
   75–80% of the fundamental. When the fundamental falls between two bins, the bin's response drops
   enough that the 2nd harmonic becomes the strongest bin. That reads as double the speed: the 180°
   spikes at 1000 and 2000 rpm.
3. **`phi0` is not a constant.** The fundamental's phase at the falling edge falls steadily with
   speed: 175.4° at 580 rpm, 170.0° at 1000, 167.1° at 1500 and 158.4° at 2000
   (`fig_phi0.png`). That is −0.67°/Hz, equivalent to a fixed ~1.9 ms offset between the pulse's
   "centre" and its mid-swing falling edge. The fixed 166.3° is off by +9° at 580 rpm and −8° at
   2000 rpm.
4. **Expensive.** With soft-float on the C6, about 20 ms of every 25.6 ms batch goes to the FFT.

## Recommended changes: FFT task

| # | Change | Why | Firmware notes |
|---|---|---|---|
| F1 | **Average blocks of 8 samples (625 Hz), FFT N = 256: a 410 ms window** | 4 revolutions at 580 rpm removes the leakage problem; 8× fewer points cuts the CPU cost | 128 is a multiple of 8, so each batch adds 16 block averages to a 256-entry ring. Frequency = (k + δ) × 5000 / (8 × 256). Phase is still referenced to the window's middle, now at first sample + (8×256 − 1)/2. Uses less RAM than v1. |
| F2 | **Search from bin 3 (≥ 7.3 Hz, 440 rpm)** | Bins 0–2 hold the mean's leakage and slow drift | Below about 440 rpm the FFT reports no estimate, and the LED goes dark after its timeout. |
| F3 | **Harmonic-sum peak selection** | Fixes fault 2. Without it, 1000 rpm goes back to 32° rms | Among local peaks at least 25% of the strongest peak's magnitude, score each by its magnitude plus the largest magnitude within ±1 bin of 2× and 3× its refined position; keep the best. About 126 bins, negligible cost. |
| F4 | Keep: Hann window, mean removal, log-parabola frequency refinement, phase at the window's middle | Tested alternatives were no better (table below) | Unchanged code paths. |
| F5 | **No prefilter** | A linear prefilter only scales and rotates the one bin used. Block averaging already nulls the frequencies that would alias onto the fundamental | Nothing to build. |

Estimated cost: about 0.58M cycles per update (3.6 ms; v1 is 20.1 ms). That's an extrapolation from
the two measured sizes, so confirm it with `kcycles` from the new build. Updates will no longer be
skipped.

## Recommended changes: LED task

| # | Change | Why | Firmware notes |
|---|---|---|---|
| L1 | **`phi0` linear in speed: phi0 = c0 + c1 × f** | Fixes fault 3. Without it, 580 and 2000 rpm are 8–10° off | Fitted values: c0 = 181.8°, c1 = −0.669 °/Hz. Two Kconfig values, e.g. keep `EST_FFT_PHI0_DEG` as c0 and add a slope in milli-degrees per Hz. Recalibrate with `fft_refine.fit_phi0([cap_600rpm, cap_2000rpm])` at the emitter distance you will use. |
| L2 | **Blank on large hand-overs.** When a new FFT result arrives, compare its phase with the old model's phase at that moment. If they differ by more than 10°, keep the new model but turn the LED off until 2 updates in a row agree within 10°. | Wrong-while-lit drops from 35% to 12.5% on the transient capture and from 4.4% to 0.4% on the weak one. No effect at steady speed (LED lit ≥ 99%). | All inside `PovChannel::run`: compute the gap before replacing `model_`, keep a counter, and gate `led_.set`. After a timeout, the first two updates also count, so the LED waits ~51 ms on start-up. |
| L3 | Keep: constant-speed carry-forward from the window's middle; the 250 ms timeout | Acceleration-aware extrapolation and an alpha-beta tracker were tested; neither helped overall (below) | Unchanged. |

## Tested and rejected

Each row changes one thing from v2. Steady rms is shown at 580/1000/1500/2000 rpm, with `phi0`
calibrated leave-one-out. Full output is in `run_log.txt`.

| Variant | Steady rms (deg) | Transient wrong-while-lit | Verdict |
|---|---|---|---|
| **v2** | 1.3 / 6.1 / 3.7 / 6.4 | 12.5% | baseline |
| Hamming window | 1.3 / 5.6 / 3.7 / 6.0 | 11.8% | about 0.5° better; optional |
| Blackman window | 2.4 / 7.2 / 2.8 / 6.1 | 11.8% | no gain |
| Strongest bin, no harmonic sum | 10.1 / 32.2 / 3.5 / 6.7 | 19.9% | needed |
| Low-pass prefilter 200 Hz / 60 Hz | 1.3 / 6.1 / 3.7 / 6.4 | 12.3% / 13.3% | no effect; adds CPU |
| High-pass prefilter 5 Hz | 1.3 / 6.2 / 3.7 / 6.4 | 12.3% | no effect |
| Least-squares sine fit for the phase | 1.3 / 6.1 / 3.7 / 6.4 | 12.9% | no effect at 410 ms |
| Frequency from phase advance between updates | 3.2 / 7.5 / 2.1 / 6.6 | 12.4% (lit 57%) | worse |
| Window sized to 6 or 8 revolutions (adaptive) | 3.2 / 7.5 / 4.4 / 7.0, 2.3 / 6.6 / 2.8 / 7.0 | 8.5% / 11.1% | no steady gain; more complex |
| Extrapolate with rate of speed change | 1.6 / 11.1 / 4.0 / 8.2 | 15.1% | worse |
| Alpha-beta tracker | 2.3 / 6.0 / 2.7 / 4.9 | 10.8% | mixed; not worth it |
| Window length 205 / 307 / 512 / 614 / 819 ms | see `fig_window_tradeoff.png` | | 410 ms is the best balance |

**Why window length matters most** (`fig_window_tradeoff.png`):
- Windows shorter than about 400 ms hold too few revolutions at low speed.
- Longer windows describe the rotor further in the past. The estimate is carried forward half the
  window plus compute time, at constant speed.
- During a coast-down, that carry-forward is the whole error. Even a perfect knowledge of the rate of
  change only brought the FFT to 21–29% of coast-down time within 10°, because the deceleration
  itself changes over the ~0.45 s involved.

## Limits and open questions

- **Speeds above 2000 rpm are untested.** The `phi0` line is extrapolated to 3500 rpm. Calibrate it
  (L1) with a capture near the top of the range during the first bench session.
- **`phi0` depends on signal strength as well as speed.** The weak capture sits about 10° off the
  line (bias −9.6°). The pulse shape changes with emitter distance, which shifts the fundamental
  relative to the edge. For the test matrix: either calibrate per distance, or report this offset as
  a real FFT error. A fixed-calibration device would show it.
- **The 1000 and 2000 rpm captures carry a 1.98 Hz disturbance** (−14 to −16 dB relative to the
  fundamental, 5–10× more baseline wander than the others). It's the same frequency at both speeds,
  so it isn't from the rotor. Those two captures leave about 5° of FFT scatter that no setting
  removed. The edges are unaffected (0.7°/1.5°). It's worth finding the source (lighting? supply?)
  before the bench sessions.
- **Spin-ups that take one revolution defeat every method,** edges included. They're short (8% of the
  transient capture); blanking keeps the FFT LED dark through most of them.

## Implementation checklist (for when C/C++ changes start)

1. `fft_task.cpp`: block averaging into a 256-entry ring; bin floor of 3; harmonic-sum peak
   selection; frequency from 625 Hz bins; window middle at first sample + (N×D − 1)/2.
2. **Dump format:** `rse_dump.py`, `capture.py` and the explorer's `half_window` all compute an FFT
   record's time from `fft_n` as idx + (fft_n − 1)/2. Have the firmware report the window span in
   samples (N × D = 2048) as `fft_n`, or those timestamps will be wrong. `frac` still holds the peak
   bin, now in 2.44 Hz bins.
3. `Kconfig.projbuild`: `EST_FFT_N` = 256, new `EST_FFT_DECIM` = 8, `phi0` c0/c1, gate degrees and count.
4. `led_task.cpp`: `phi0(f)` in `FftPredictor`; hand-over gate in `PovChannel::run`.
5. **Verify:** capture with the new build, then compare its records to
   `fft_refine.simulate(cap, fft_refine.V2)` as the parity check does. It should match to float
   precision. Check `kcycles` against the ~580k estimate.

## What this means for the study and poster

- A fair comparison now has a tuned FFT. The edge estimator should get the same treatment. Its
  5-period averaging hurts during coast-downs: within 10° for 16% of the time, against 44% with no
  averaging. Sweep that before the bench sessions, the same way.
- Your hypothesis that the FFT would cope better with varying RPM is not supported. The FFT is
  structurally slower: its estimate describes the rotor about 0.2 s in the past, and it can't
  extrapolate through changing deceleration. What it can do well is know when it's wrong, which is
  what blanking uses.
- The weak-signal result is mixed. FFT v2 is wrong less often while lit (0.4% vs 1.0%), but it has a
  calibration offset that the edges don't have. The two-distance test will show which effect wins.
- Good poster material: `fig_v1_vs_v2.png` (before/after), `fig_window_tradeoff.png` (the core
  trade-off), `fig_phi0.png` (an unexpected physical effect) and `fig_transient.png` (blanking).

![v1 vs v2](fig_v1_vs_v2.png)
![window trade-off](fig_window_tradeoff.png)
![phi0 vs speed](fig_phi0.png)
![transient](fig_transient.png)
