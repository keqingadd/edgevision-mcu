#ifndef EV_MODEL_H
#define EV_MODEL_H
#include <stdint.h>

#define EV_IN_H 96
#define EV_IN_W 96
#define EV_GRID 4
#define EV_NEG_CLASS 0
#define EV_POS_CLASS 1

/* 输入是 96x96 的 int8 灰度图（= 像素 - 128）。
   输出 grid 是 4x4 的粗定位网格（0..127，越大越异常），logits 是两分类原始分数。
   返回 P(defect) * 1000，范围 0..1000。 */
int model_forward(const int8_t *img, int8_t grid[EV_GRID * EV_GRID], int32_t logits[2]);
int model_score(const int32_t logits[2]);

#endif
