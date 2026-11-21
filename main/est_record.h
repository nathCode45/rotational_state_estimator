#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One result from either estimator. Stored in the results ring and sent in each dump;
// tools/rse_dump.py unpacks it as struct "<IBBHfff", so the layout must not change.
typedef struct __attribute__((packed)) {
    // Samples are numbered 0, 1, 2, ... from the start of the ADC stream (one every 200 us).
    // idx is a position in that numbering.
    //   edge: the last sample before the signal fell through its midpoint. The edge itself
    //         happened between idx and idx + 1, at idx + frac.
    //   fft:  the first sample of the window that was analysed.
    uint32_t idx;

    // Which estimator produced this record: EST_METHOD_EDGE or EST_METHOD_FFT.
    uint8_t  method;

    // Status bits, see EST_FLAG_* below. Check EST_FLAG_VALID before trusting freq_hz.
    uint8_t  flags;

    // fft: how much CPU time this update took, in thousands of cycles. edge: always 0.
    uint16_t kcycles;

    // edge: how far past sample idx the edge happened, from 0 to 1 (0.25 = a quarter of the
    //       way to the next sample). Lets the edge time be finer than one sample.
    // fft:  the index of the FFT bin with the strongest peak.
    float    frac;

    // Estimated rotation speed in revolutions per second. 0 when there is no estimate.
    float    freq_hz;

    // edge: always 0 (not measured).
    // fft:  phase of the signal at the middle of the window, in degrees, before the
    //       phi0 offset is applied.
    float    phase_deg;
} est_record_t;

enum {
    EST_METHOD_EDGE = 0,
    EST_METHOD_FFT = 1,
};

enum {
    EST_FLAG_VALID       = 1 << 0,  // the estimate can be used
    EST_FLAG_LOW_PEAK    = 1 << 1,  // fft: no clear peak, so the rotor is probably stopped
    EST_FLAG_BAD_SAMPLES = 1 << 2,  // fft: the window contained invalid ADC readings
};

#ifdef __cplusplus
}
static_assert(sizeof(est_record_t) == 20, "est_record_t is part of the dump format");
#else
_Static_assert(sizeof(est_record_t) == 20, "est_record_t is part of the dump format");
#endif
