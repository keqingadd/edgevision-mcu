#ifndef EV_PREPROCESS_H
#define EV_PREPROCESS_H
#include <stdint.h>

/* 192x192 灰度 -> 96x96 int8：2x2 盒式平均后减 128（等价于 x/127.5-1 再乘 127）。 */
void ev_down2x2(const uint8_t *src, int8_t *dst);

#endif
