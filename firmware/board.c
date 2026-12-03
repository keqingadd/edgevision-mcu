#include "board.h"

/* HSI 16MHz，APB1=APB2=16MHz，115200 -> BRR = 16e6/(16*115200) = 8.68 -> 0x8B */
#define BRR_921600_16M 0x11u  /* 16e6/(16*921600)=1.085 -> 1 + 1/16 */

static void gpio_af7(void) {
    /* PA2/PA3 -> USART2，PA9/PA10 -> USART1，AF7 */
    RCC->AHB1ENR |= (1u << 0);
    for (int pin = 2; pin <= 3; pin++) {
        GPIOA->MODER = (GPIOA->MODER & ~(3u << (pin * 2))) | (2u << (pin * 2));
        GPIOA->AFR[0] = (GPIOA->AFR[0] & ~(0xFu << (pin * 4))) | (7u << (pin * 4));
    }
    for (int pin = 9; pin <= 10; pin++) {
        GPIOA->MODER = (GPIOA->MODER & ~(3u << (pin * 2))) | (2u << (pin * 2));
        GPIOA->AFR[1] = (GPIOA->AFR[1] & ~(0xFu << ((pin - 8) * 4))) | (7u << ((pin - 8) * 4));
    }
}

void board_init(void) {
    gpio_af7();
    RCC->APB2ENR |= (1u << 4);   /* USART1 */
    RCC->APB1ENR |= (1u << 17);  /* USART2 */
    USART1->BRR = BRR_921600_16M;
    USART2->BRR = BRR_921600_16M;
    USART1->CR1 = USART_CR1_UE | USART_CR1_TE | USART_CR1_RE;
    USART2->CR1 = USART_CR1_UE | USART_CR1_TE | USART_CR1_RE;
}

void uart_putc(USART_TypeDef *u, char c) {
    while (!(u->SR & USART_SR_TXE)) { }
    u->DR = (uint8_t)c;
}

void uart_puts(USART_TypeDef *u, const char *s) {
    while (*s) uart_putc(u, *s++);
}

void uart_putu(USART_TypeDef *u, uint32_t v) {
    char tmp[10];
    int n = 0;
    if (v == 0) { uart_putc(u, '0'); return; }
    while (v && n < 10) { tmp[n++] = (char)('0' + v % 10); v /= 10; }
    while (n--) uart_putc(u, tmp[n]);
}

void uart_puthex2(USART_TypeDef *u, uint8_t v) {
    const char *h = "0123456789abcdef";
    uart_putc(u, h[(v >> 4) & 0xF]);
    uart_putc(u, h[v & 0xF]);
}

int uart_getc(USART_TypeDef *u) {
    if (u->SR & USART_SR_RXNE) return (int)(u->DR & 0xFF);
    return -1;
}
