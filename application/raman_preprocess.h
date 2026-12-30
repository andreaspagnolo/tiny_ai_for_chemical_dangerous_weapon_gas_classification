#ifndef RAMAN_PREPROCESS_H
#define RAMAN_PREPROCESS_H

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include "raman_model.h"

/* Raw intensities in the dataset's Raman-shift order. Use the default
 * round-to-nearest-even mode and compile without fast-math. */
static inline bool raman_preprocess(const float raw[RAMAN_POINTS],
                                   int8_t input[RAMAN_POINTS])
{
    double mean = 0.0;
    for (int i = 0; i < RAMAN_POINTS; ++i) {
        if (!isfinite(raw[i])) return false;
        mean += raw[i];
    }
    mean /= RAMAN_POINTS;

    double variance = 0.0;
    for (int i = 0; i < RAMAN_POINTS; ++i) {
        const double delta = raw[i] - mean;
        variance += delta * delta;
    }
    const double stddev = sqrt(variance / RAMAN_POINTS);
    if (stddev < RAMAN_EPSILON) return false;

    for (int i = 0; i < RAMAN_POINTS; ++i) {
        const double z = (raw[i] - mean) / stddev;
        const double clipped = fmax(-RAMAN_CLIP, fmin(RAMAN_CLIP, z));
        const float value = (float)(clipped / RAMAN_CLIP);
        const float q = nearbyintf(value / RAMAN_INPUT_SCALE + RAMAN_INPUT_ZERO_POINT);
        input[i] = (int8_t)fmaxf(-128.0f, fminf(127.0f, q));
    }
    return true;
}

#endif
