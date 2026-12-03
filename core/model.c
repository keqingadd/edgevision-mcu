/* 端侧 int8 推理：conv(1->16,s2) -> dw(16,s2) -> pw(16->32) -> dw(32,s2) -> pw(32->64)
 * -> 全局 max -> fc(64->2)。权重由 model/export_int8.py 生成。 */
#include <stddef.h>

#include "model.h"
#include "model_data.h"
#include "quant.h"

#define C1_H 48
#define C1_W 48
#define C2_H 24
#define C2_W 24
#define C3_H 12
#define C3_W 12

static int8_t buf_a[EV_IN_H / 2 * EV_IN_W / 2 * 16];   /* 48x48x16 */
static int8_t buf_b[24 * 24 * 16];                     /* 24x24x16 */
static int8_t buf_c[24 * 24 * 32];                     /* 24x24x32 */
static int8_t buf_d[12 * 12 * 32];                     /* 12x12x32 */
static int8_t buf_e[12 * 12 * 64];                     /* 12x12x64 */

static inline int8_t clamp_i8(int32_t v)
{
    if (v > 127) return 127;
    if (v < -128) return -128;
    return (int8_t)v;
}

/* 3x3 stride 2 depthwise：权重 [C][9]，每个通道只和自己的 3x3 做乘加 */
static void dwconv3x3s2(const int8_t *in, int h, int w, int ch, const int8_t *wgt,
                        const ev_requant *q, int8_t *out, int oh, int ow)
{
    for (int oy = 0; oy < oh; oy++) {
        for (int ox = 0; ox < ow; ox++) {
            int8_t *op = out + ((size_t)oy * ow + ox) * ch;
            for (int c = 0; c < ch; c++) {
                const int8_t *wk = wgt + (size_t)c * 9;
                int32_t acc = 0;
                for (int ky = 0; ky < 3; ky++) {
                    int iy = oy * 2 + ky - 1;
                    if (iy < 0 || iy >= h) continue;          /* relu 后填充 0 */
                    for (int kx = 0; kx < 3; kx++) {
                        int ix = ox * 2 + kx - 1;
                        if (ix < 0 || ix >= w) continue;
                        acc += (int32_t)in[((size_t)iy * w + ix) * ch + c] * wk[ky * 3 + kx];
                    }
                }
                int8_t v = ev_rq_c(acc, q, c);
                op[c] = v > 0 ? v : 0;
            }
        }
    }
}

/* 1x1 卷积 */
static void pwconv(const int8_t *in, int hw, int cin, const int8_t *wgt,
                   int cout, const ev_requant *q, int8_t *out)
{
    for (int i = 0; i < hw; i++) {
        const int8_t *xp = in + (size_t)i * cin;
        for (int oc = 0; oc < cout; oc++) {
            const int8_t *wp = wgt + (size_t)oc * cin;
            int32_t acc = 0;
            for (int c = 0; c < cin; c++) acc += (int32_t)xp[c] * wp[c];
            int8_t v = ev_rq_c(acc, q, oc);
            out[(size_t)i * cout + oc] = v > 0 ? v : 0;
        }
    }
}

static int32_t g_max[64];

int model_forward(const int8_t *img, int8_t grid[16], int32_t logits[2])
{
    /* 1) conv 1->16：零填充必须补 0。输入按 x*127 归一化，q=0 就是实数 0；
     * 补 -128 等于在图像外面加一圈黑边，bottle 的 AUROC 会从 0.89 掉到 0.72。 */
    for (int oy = 0; oy < C1_H; oy++) {
        for (int ox = 0; ox < C1_W; ox++) {
            for (int oc = 0; oc < 16; oc++) {
                int32_t acc = 0;
                const int8_t *wk = W_C1 + (size_t)oc * 9;
                for (int ky = 0; ky < 3; ky++) {
                    int iy = oy * 2 + ky - 1;
                    for (int kx = 0; kx < 3; kx++) {
                        int ix = ox * 2 + kx - 1;
                        int8_t v = 0;
                        if (iy >= 0 && iy < EV_IN_H && ix >= 0 && ix < EV_IN_W)
                            v = img[(size_t)iy * EV_IN_W + ix];
                        acc += (int32_t)v * wk[ky * 3 + kx];
                    }
                }
                int8_t r = ev_rq_c(acc, RQ_C1, oc);
                buf_a[((size_t)oy * C1_W + ox) * 16 + oc] = r > 0 ? r : 0;
            }
        }
    }

    /* 2) depthwise 16, stride 2 */
    dwconv3x3s2(buf_a, C1_H, C1_W, 16, W_D2, RQ_D2, buf_b, C2_H, C2_W);
    /* 3) pointwise 16->32 */
    pwconv(buf_b, C2_H * C2_W, 16, W_P2, 32, RQ_P2, buf_c);
    /* 4) depthwise 32, stride 2 */
    dwconv3x3s2(buf_c, C2_H, C2_W, 32, W_D3, RQ_D3, buf_d, C3_H, C3_W);
    /* 5) pointwise 32->64 */
    pwconv(buf_d, C3_H * C3_W, 32, W_P3, 64, RQ_P3, buf_e);

    /* 6) 全局 max（通道内） */
    for (int c = 0; c < 64; c++) g_max[c] = -128;
    for (int i = 0; i < C3_H * C3_W; i++) {
        for (int c = 0; c < 64; c++) {
            int8_t v = buf_e[(size_t)i * 64 + c];
            if (v > g_max[c]) g_max[c] = v;
        }
    }

    /* 7) fc 64->2 */
    for (int o = 0; o < 2; o++) {
        int32_t acc = B_FC[o];
        const int8_t *wp = W_FC + (size_t)o * 64;
        for (int c = 0; c < 64; c++) acc += (int32_t)g_max[c] * wp[c];
        logits[o] = acc;
    }

    /* 8) 4x4 网格热力图（通道 + 3x3 空间取最大） */
    for (int by = 0; by < 4; by++) {
        for (int bx = 0; bx < 4; bx++) {
            int8_t m = -128;
            for (int dy = 0; dy < 3; dy++) {
                for (int dx = 0; dx < 3; dx++) {
                    int y = by * 3 + dy;
                    int x = bx * 3 + dx;
                    if (y >= C3_H || x >= C3_W) continue;
                    for (int c = 0; c < 64; c++) {
                        int8_t v = buf_e[((size_t)y * C3_W + x) * 64 + c];
                        if (v > m) m = v;
                    }
                }
            }
            grid[by * 4 + bx] = m;
        }
    }
    return 0;
}

int model_score(const int32_t logits[2])
{
    int32_t v = logits[1] - logits[0] - EV_SCORE_OFF;
    if (v < 0) return 0;
    if (v > 999999) return 999999;
    return (int)v;
}
