#include <string.h>
#include "sdkconfig.h"
#include "adc_ring.h"
#include "clock_map.h"
#include "est_record.h"
#include "led_task.h"
#include "edge_estimator.h"

#define FS_HZ CONFIG_ADC_RING_SAMPLE_HZ

#if FS_HZ != 5000
#error "The edge filter coefficients are for 5 kHz. Recompute them with scipy.signal.butter(2, 800, fs=<rate>)."
#endif

// 2nd-order Butterworth low-pass at 800 Hz for fs = 5 kHz: scipy.signal.butter(2, 800, fs=5000).
// The same filter rse_lab/pulses.py uses, but run forwards only.
#define LPF_B0 0.14532388f
#define LPF_B1 0.29064777f
#define LPF_B2 0.14532388f
#define LPF_A1 (-0.67102909f)
#define LPF_A2 0.25232463f
// How far the filter delays the signal, in samples: scipy.signal.group_delay at low frequency.
#define LPF_DELAY_SAMPLES 1.29f

#define HYST 0.25f              // re-arm once the signal is this fraction of the swing above mid
// Smallest tracked swing, in counts, that counts as a signal (Kconfig EST_EDGE_MIN_SWING).
// Wi-Fi step artifacts reach 40-75 counts; a weak emitter can swing as little as ~150.
#ifdef CONFIG_EST_EDGE_MIN_SWING
#define MIN_SWING ((float)CONFIG_EST_EDGE_MIN_SWING)
#else
#define MIN_SWING 100.0f
#endif
#define MAX_PERIOD_S 0.5f       // longer gaps between edges mean the rotor stopped
#define RANGE_DECAY (1.0f / FS_HZ)  // hi and lo drift together with a ~1 s time constant

// Clears all estimator state so the next sample starts it fresh.
// Params:  e - estimator state to clear
// Returns: nothing
void edge_reset(edge_est_t *e)
{
    memset(e, 0, sizeof(*e));
}

// Runs one sample through the 800 Hz Butterworth low-pass.
// Params:  e - estimator state; its filter memory (z1, z2) is updated
//          x - raw ADC sample, in counts
// Returns: the filtered sample, in counts
static float lowpass(edge_est_t *e, float x)
{
    // Transposed direct form II.
    float y = LPF_B0 * x + e->z1;
    e->z1 = LPF_B1 * x - LPF_A1 * y + e->z2;
    e->z2 = LPF_B2 * x - LPF_A2 * y;
    return y;
}

// Initializes the filter, range tracker and previous sample from the first good sample.
// Params:  e - estimator state to initialize; sets started = true
//          x - first valid ADC sample, in counts
// Returns: nothing
static void start(edge_est_t *e, float x)
{
    // Start the filter as if x had been its input forever, so it doesn't ring at startup.
    e->z1 = (1.0f - LPF_B0) * x;
    e->z2 = (LPF_B2 - LPF_A2) * x;
    e->hi = e->lo = e->prev_y = x;
    e->started = true;
}

// Updates the decaying high/low envelope of the filtered signal.
// Params:  e - estimator state; its hi and lo are updated
//          y - filtered sample, in counts
// Returns: nothing
static void track_range(edge_est_t *e, float y)
{
    float span = e->hi - e->lo;
    if (y > e->hi) {
        e->hi = y;
    } else {
        e->hi -= span * RANGE_DECAY;
    }
    if (y < e->lo) {
        e->lo = y;
    } else {
        e->lo += span * RANGE_DECAY;
    }
}

// Records a falling edge: computes the frequency when a previous edge gives a valid period,
// then hands the same est_record_t to the results ring and to the LED task.
// Params:  e    - estimator state; its last edge (have_edge, last_idx, last_frac) is updated
//          idx  - sample index just before the crossing
//          frac - fractional position of the crossing past idx, in samples (may be negative)
// Returns: nothing
static void emit_edge(edge_est_t *e, uint32_t idx, float frac)
{
    // The filter-delay correction can push frac below 0; move whole samples into idx.
    while (frac < 0.0f) {
        frac += 1.0f;
        idx--;
    }

    est_record_t r = {
        .idx = idx,
        .method = EST_METHOD_EDGE,
        .frac = frac,
    };
    if (e->have_edge) {
        float period = (float)(int32_t)(idx - e->last_idx) + (frac - e->last_frac);
        if (period > 0.0f && period <= MAX_PERIOD_S * FS_HZ) {
            r.freq_hz = FS_HZ / period;
            r.flags = EST_FLAG_VALID;
        }
    }
    e->have_edge = true;
    e->last_idx = idx;
    e->last_frac = frac;
    adc_ring_add_result(&r);
    // Phase 0 is at the edge itself, so that is the time the LED task needs.
    led_task_on_estimate(&r, clock_map_idx_to_us(idx, frac));
}

// Feeds a block of ADC samples through the estimator, emitting a record for each falling edge.
// Params:  e         - estimator state, carried between calls
//          samples   - raw ADC samples, in counts; 0xFFFF marks an invalid reading
//          n         - number of samples in the block
//          first_idx - sample index of samples[0]
//          after_gap - true if samples were dropped before this block; resets the estimator
// Returns: nothing (edges are reported through adc_ring_add_result and led_task_on_estimate)
void edge_push(edge_est_t *e, const uint16_t *samples, size_t n, uint32_t first_idx, bool after_gap)
{
    if (after_gap) {
        edge_reset(e);
    }
    for (size_t i = 0; i < n; i++) {
        float x;
        if (samples[i] == 0xFFFF) {
            if (!e->started) {
                continue;
            }
            x = e->last_x;  // invalid reading: hold the last good one
        } else {
            x = samples[i];
            e->last_x = x;
        }
        if (!e->started) {
            start(e, x);
            continue;
        }

        float y = lowpass(e, x);
        track_range(e, y);
        float swing = e->hi - e->lo;
        float mid = 0.5f * (e->hi + e->lo);
        if (swing < MIN_SWING) {
            e->armed = false;  // no usable signal
        } else {
            if (!e->armed && y > mid + HYST * swing) {
                e->armed = true;
            }
            if (e->armed && e->prev_y >= mid && y < mid) {
                // The crossing lies between the previous sample and this one.
                float frac = (e->prev_y - mid) / (e->prev_y - y);
                emit_edge(e, first_idx + (uint32_t)i - 1, frac - LPF_DELAY_SAMPLES);
                e->armed = false;
            }
        }
        e->prev_y = y;
    }
}
