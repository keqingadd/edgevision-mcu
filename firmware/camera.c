#include "camera.h"
#include "quant.h"
#include "model_data.h"
#include "model.h"
#include "board.h"

#define CAM_W 192
#define CAM_H 192
#define CAM_PIXELS (CAM_W * CAM_H)

volatile uint32_t g_frames_ok = 0;
volatile uint32_t g_frames_bad = 0;

/* 只缓存中心 96x96 ROI（原生像素），192x192 整帧边收边丢 */
static int8_t img96[EV_IN_H * EV_IN_W];

static uint16_t crc16_update(uint16_t crc, uint8_t b) {
    crc ^= (uint16_t)b << 8;
    for (int i = 0; i < 8; i++)
        crc = (crc & 0x8000) ? (uint16_t)((crc << 1) ^ 0x1021) : (uint16_t)(crc << 1);
    return crc;
}

static void report(uint16_t seq, int score, int8_t grid[16]) {
    uart_puts(USART1, "RES seq=");
    uart_putu(USART1, seq);
    uart_puts(USART1, " score=");
    uart_putu(USART1, (uint32_t)(score < 0 ? 0 : score));
    uart_puts(USART1, " thr=");
    uart_putu(USART1, (uint32_t)EV_THRESHOLD);
    uart_puts(USART1, " v=");
    uart_putu(USART1, (uint32_t)(score >= EV_THRESHOLD ? 1 : 0));
    uart_puts(USART1, " grid=");
    for (int i = 0; i < 16; i++) {
        uart_puthex2(USART1, (uint8_t)grid[i]);
        if (i != 15) uart_putc(USART1, ',');
    }
    uart_puts(USART1, "\n");
}

static void process_frame(uint16_t seq) {
    int8_t grid[16];
    int32_t logits[2];
    if (model_forward(img96, grid, logits) != 0) return;
    report(seq, model_score(logits), grid);
}

typedef enum {
    S_HDR0, S_HDR1, S_LEN0, S_LEN1, S_SEQ0, S_SEQ1, S_W, S_H, S_PAYLOAD, S_CRC0, S_CRC1
} parse_state;

static parse_state st = S_HDR0;
static uint16_t f_len, f_seq, f_crc, f_rx_crc;
static uint8_t f_w, f_h;
static uint16_t f_idx;

void camera_feed(uint8_t b) {
    switch (st) {
    case S_HDR0: if (b == 0xAA) st = S_HDR1; break;
    case S_HDR1: st = (b == 0x55) ? S_LEN0 : (b == 0xAA ? S_HDR1 : S_HDR0); break;
    case S_LEN0: f_len = b; st = S_LEN1; break;
    case S_LEN1: f_len |= (uint16_t)b << 8; st = S_SEQ0; f_crc = 0xFFFF; break;
    case S_SEQ0: f_seq = b; f_crc = crc16_update(f_crc, b); st = S_SEQ1; break;
    case S_SEQ1: f_seq |= (uint16_t)b << 8; f_crc = crc16_update(f_crc, b); st = S_W; break;
    case S_W: f_w = b; f_crc = crc16_update(f_crc, b); st = S_H; break;
    case S_H: f_h = b; f_crc = crc16_update(f_crc, b); f_idx = 0; st = S_PAYLOAD; break;
    case S_PAYLOAD:
        if (f_idx < CAM_PIXELS) {
            int x = f_idx % CAM_W, y = f_idx / CAM_W;
            if (x >= (CAM_W - EV_IN_W) / 2 && x < (CAM_W + EV_IN_W) / 2 &&
                y >= (CAM_H - EV_IN_H) / 2 && y < (CAM_H + EV_IN_H) / 2)
                img96[(y - (CAM_H - EV_IN_H) / 2) * EV_IN_W + (x - (CAM_W - EV_IN_W) / 2)] =
                    (int8_t)((int)b - 128);
        }
        f_crc = crc16_update(f_crc, b);
        if (++f_idx >= f_len) st = S_CRC0;
        break;
    case S_CRC0: f_rx_crc = b; st = S_CRC1; break;
    case S_CRC1:
        f_rx_crc |= (uint16_t)b << 8;
        if (f_rx_crc == f_crc && f_w == CAM_W && f_h == CAM_H && f_len == CAM_PIXELS) {
            g_frames_ok++;
            process_frame(f_seq);
        } else {
            g_frames_bad++;
        }
        st = S_HDR0;
        break;
    }
}
