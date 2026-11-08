#include <stddef.h>
#include "sdkconfig.h"
#include "clock_map.h"

// 64 batches = 1.6 s at 5 kHz: long enough to catch one batch that reached code promptly,
// short enough to follow the slow drift between the ADC clock and esp_timer.
#define WINDOW 64
#define US_PER_S 1000000
#define FS_HZ CONFIG_ADC_RING_SAMPLE_HZ

static int64_t s_offsets[WINDOW];
static size_t s_head;
static size_t s_count;
static int64_t s_offset_us;

void clock_map_update(uint32_t end_idx, int64_t t_us, bool reset)
{
    if (reset) {
        s_count = 0;
    }
    // The batch's last sample (end_idx - 1) was taken at offset + (end_idx - 1) * 200 us. The batch
    // reached code some delay after that, so this candidate is the offset plus that delay.
    s_offsets[s_head] = t_us - (int64_t)(end_idx - 1) * US_PER_S / FS_HZ;
    s_head = (s_head + 1) % WINDOW;
    if (s_count < WINDOW) {
        s_count++;
    }

    // The smallest candidate had the least delay, so it is the best estimate of the offset.
    int64_t best = INT64_MAX;
    for (size_t i = 0; i < s_count; i++) {
        size_t j = (s_head + WINDOW - 1 - i) % WINDOW;
        if (s_offsets[j] < best) {
            best = s_offsets[j];
        }
    }
    s_offset_us = best;
}

int64_t clock_map_idx_to_us(uint32_t idx, float frac)
{
    return s_offset_us + ((int64_t)idx * US_PER_S + (int64_t)(frac * US_PER_S)) / FS_HZ;
}
