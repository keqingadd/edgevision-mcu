#include "board.h"
#include "camera.h"

int main(void) {
    board_init();
    uart_puts(USART1, "EVBOOT edgevision-mcu\n");
    for (;;) {
        int c = uart_getc(USART2);
        if (c >= 0) camera_feed((uint8_t)c);
    }
}
