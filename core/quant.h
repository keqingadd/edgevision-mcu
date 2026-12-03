#ifndef EV_QUANT_H
#define EV_QUANT_H
#include <stdint.h>

/* 定点重量化：acc 是 int32 累加器，mult/shift 把 (s_w * s_x / s_out) 近似成 mult / 2^shift。
   mult 用 int32（最大约 2^31/128，保证 acc*mult 不溢出 int64）。 */
typedef struct { int32_t mult; uint8_t shift; } ev_requant;

static inline int8_t ev_rq(int32_t acc, ev_requant q) {
    int64_t v = (int64_t)acc * (int64_t)q.mult;
    v += (int64_t)1 << (q.shift - 1);          /* 四舍五入 */
    v >>= q.shift;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

/* per-channel 版本：qs[oc] 是第 oc 个输出通道的 (mult, shift)。 */
static inline int8_t ev_rq_c(int32_t acc, const ev_requant *qs, int oc) {
    int64_t v = (int64_t)acc * (int64_t)qs[oc].mult;
    v += (int64_t)1 << (qs[oc].shift - 1);
    v >>= qs[oc].shift;
    if (v > 127) v = 127;
    if (v < -128) v = -128;
    return (int8_t)v;
}

static inline int8_t ev_relu(int8_t v) { return v < 0 ? 0 : v; }

#endif
