#include "preprocess.h"

void ev_down2x2(const uint8_t *src, int8_t *dst) {
    for (int y = 0; y < 96; y++) {
        for (int x = 0; x < 96; x++) {
            const uint8_t *p = src + (y * 2) * 192 + (x * 2);
            int sum = p[0] + p[1] + p[192] + p[193];
            dst[y * 96 + x] = (int8_t)((sum + 2) / 4 - 128);
        }
    }
}
