#ifndef EV_CAMERA_H
#define EV_CAMERA_H
#include <stdint.h>
void camera_feed(uint8_t byte);
extern volatile uint32_t g_frames_ok;
extern volatile uint32_t g_frames_bad;
#endif
