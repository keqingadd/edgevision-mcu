#ifndef EV_BOARD_H
#define EV_BOARD_H
#include <stdint.h>

/* 只定义用到的寄存器，避免引入 ST 的整包 CMSIS 头。 */
typedef struct {
    volatile uint32_t SR, DR, BRR, CR1, CR2, CR3, GTPR;
} USART_TypeDef;

typedef struct {
    volatile uint32_t CR, PLLCFGR, CFGR, CIR, AHB1RSTR, AHB2RSTR, AHB3RSTR, RES0,
        APB1RSTR, APB2RSTR, RES1, RES2, AHB1ENR, AHB2ENR, AHB3ENR, RES3,
        APB1ENR, APB2ENR;
} RCC_TypeDef;

typedef struct {
    volatile uint32_t MODER, OTYPER, OSPEEDR, PUPDR, IDR, ODR, BSRR, LCKR, AFR[2];
} GPIO_TypeDef;

#define USART1 ((USART_TypeDef *)0x40011000UL)
#define USART2 ((USART_TypeDef *)0x40004400UL)
#define RCC    ((RCC_TypeDef *)0x40023800UL)
#define GPIOA  ((GPIO_TypeDef *)0x40020000UL)

#define USART_SR_RXNE (1u << 5)
#define USART_SR_TXE  (1u << 7)
#define USART_CR1_RE  (1u << 2)
#define USART_CR1_TE  (1u << 3)
#define USART_CR1_UE  (1u << 13)

void board_init(void);
void uart_putc(USART_TypeDef *u, char c);
void uart_puts(USART_TypeDef *u, const char *s);
void uart_putu(USART_TypeDef *u, uint32_t v);
void uart_puthex2(USART_TypeDef *u, uint8_t v);
int  uart_getc(USART_TypeDef *u);

#endif
