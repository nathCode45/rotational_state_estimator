#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// One result from either estimator. Stored in the results ring and sent in each dump;
// tools/rse_dump.py unpacks it as struct "<IBBHfff", so the layout must not change.
typedef struct __attribute__((packed)) {
    uint32_t idx;        // edge: whole-sample part of the edge's position
                         // fft: sample index of the first sample in the window
    uint8_t  method;     // EST_METHOD_EDGE or EST_METHOD_FFT
    uint8_t  flags;      // EST_FLAG_* bits
    uint16_t kcycles;    // fft: CPU cycles spent on this update / 1000; edge: 0
    float    frac;       // edge: fraction of a sample past idx (0..1); fft: peak bin number
    float    freq_hz;    // revolutions per second; 0 when unknown
    float    phase_deg;  // edge: always 0; fft: phase at the window's middle, before phi0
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
