/*
 * hal_motion_map.c -- the ISP 3D noise reducer's per-block motion map (T31)
 *
 * The T31 ISP's 3D-NR (MDNS) decides, per block and per frame, whether the
 * scene moved, to choose how much temporal filtering the block gets. It
 * DMA-writes those decisions into rmem on every frame, next to its reference
 * frames. Nothing in libimp exposes them; they are read here straight from
 * memory, which makes a motion detector that costs the CPU one copy per frame.
 *
 * Layout. Found on a T31N + JXQ03P (2304x1296) camera, 2026-12-12; the
 * geometry rule is the one open-tx-isp's tx_isp_mdns_layout_build() programs
 * (it calls this region the MDNS "reference" banks):
 *   ISP core 0x13300000 + 0x7824  luma reference stride (frame width, 2304)
 *                       + 0x7830  physical address of bank 0
 *                       + 0x7834  row stride: ceil(width / 32) rounded up to
 *                                 8 (72)
 *                       + 0x789c  [31:16] frame height (1296)
 *   a bank is ceil(height / 16) + 1 rows of that stride; the map is rows
 *   1..ceil(height / 16), ceil(width / 32) bytes each: one byte per 32x16
 *   block, 255 = still, lower = moving. The ISP rewrites it in a ~10 ms
 *   burst once per frame.
 *   With isp_memopt = 0 the driver gives four banks (0x7830/40/48/50); with
 *   isp_memopt set (as on the test camera) all four are this one. Which bank
 *   holds the newest map in the four-bank case is untested: this reads bank 0.
 *
 * Other SoCs answer RSS_ERR_NOTSUP.
 */

#include <errno.h>
#include <fcntl.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <unistd.h>

#include "hal_internal.h"

#if defined(PLATFORM_T31)

#define MM_REG_PAGE 0x13307000UL /* ISP core + 0x7000 */
#define MM_REG_YREF_STRIDE 0x824 /* luma reference stride = frame width */
#define MM_REG_ADDR 0x830        /* MDNS buffer physical address */
#define MM_REG_STRIDE 0x834      /* map row stride in bytes */
#define MM_REG_SIZE 0x89c        /* [31:16] frame height */
#define MM_BLOCK_W 32
#define MM_BLOCK_H 16

static struct {
    int fd;
    volatile uint32_t *regs;
    void *page;
    size_t page_len;
    const volatile uint8_t *map; /* row 1 of bank 0: the first map row */
    int stride;                  /* bytes per map row (>= cols) */
    uint32_t base;
    rss_isp_motion_map_info_t info;
} g_mm = {.fd = -1};

static void mm_unmap_buffer(void)
{
    if (g_mm.page)
        munmap(g_mm.page, g_mm.page_len);
    g_mm.page = NULL;
    g_mm.map = NULL;
    g_mm.base = 0;
}

/* (re)map the buffer the ISP currently points at; 0 when ready */
static int mm_attach(void)
{
    if (g_mm.fd < 0) {
        g_mm.fd = open("/dev/mem", O_RDONLY | O_SYNC);
        if (g_mm.fd < 0)
            return -errno;
    }
    if (!g_mm.regs) {
        void *r = mmap(NULL, 0x1000, PROT_READ, MAP_SHARED, g_mm.fd, MM_REG_PAGE);
        if (r == MAP_FAILED)
            return -errno;
        g_mm.regs = r;
    }
    uint32_t base = g_mm.regs[MM_REG_ADDR / 4];
    if (!base)
        return -EAGAIN; /* 3D-NR not running (yet) */
    if (base == g_mm.base && g_mm.map)
        return 0;

    int stride = (int)g_mm.regs[MM_REG_STRIDE / 4];
    int width = (int)(g_mm.regs[MM_REG_YREF_STRIDE / 4] & 0xffff);
    int height = (int)(g_mm.regs[MM_REG_SIZE / 4] >> 16);
    int cols = (width + MM_BLOCK_W - 1) / MM_BLOCK_W;
    int rows = (height + MM_BLOCK_H - 1) / MM_BLOCK_H;
    if (width <= 0 || height <= 0 || stride < cols || stride > 512 || stride % 4)
        return -EPROTO;

    mm_unmap_buffer();
    unsigned long pg = base & ~0xfffUL;
    /* one header row, then the map rows */
    size_t need = (base - pg) + (size_t)stride * (rows + 1);
    g_mm.page_len = (need + 0xfff) & ~0xfffUL;
    void *p = mmap(NULL, g_mm.page_len, PROT_READ, MAP_SHARED, g_mm.fd, pg);
    if (p == MAP_FAILED)
        return -errno;
    g_mm.page = p;
    g_mm.map = (const volatile uint8_t *)p + (base - pg) + stride;
    g_mm.stride = stride;
    g_mm.base = base;
    g_mm.info.cols = cols;
    g_mm.info.rows = rows;
    g_mm.info.block_w = MM_BLOCK_W;
    g_mm.info.block_h = MM_BLOCK_H;
    g_mm.info.frame_w = width;
    g_mm.info.frame_h = height;
    HAL_LOG_INFO("motion map: buffer 0x%08x, %dx%d blocks of %dx%d over %dx%d", base, cols, rows,
                 g_mm.info.block_w, MM_BLOCK_H, width, height);
    return 0;
}

int hal_isp_get_motion_map_info(void *ctx, rss_isp_motion_map_info_t *info)
{
    (void)ctx;
    if (!info)
        return RSS_ERR_INVAL;
    int ret = mm_attach();
    if (ret != 0)
        return ret;
    *info = g_mm.info;
    return RSS_OK;
}

int hal_isp_read_motion_map(void *ctx, uint8_t *dst, int size)
{
    (void)ctx;
    if (!dst)
        return RSS_ERR_INVAL;
    int ret = mm_attach();
    if (ret != 0)
        return ret;
    int n = g_mm.info.cols * g_mm.info.rows;
    if (size < n)
        return RSS_ERR_INVAL;
    /* the mapping is uncached: word loads, ~4x faster than byte loads;
     * rows start word-aligned (stride % 4 == 0, base 8-byte aligned) */
    int cols = g_mm.info.cols, words = cols / 4;
    for (int r = 0; r < g_mm.info.rows; r++) {
        const volatile uint8_t *row = g_mm.map + (size_t)r * g_mm.stride;
        const volatile uint32_t *s = (const volatile uint32_t *)row;
        uint8_t *d = dst + (size_t)r * cols;
        for (int i = 0; i < words; i++) {
            uint32_t w = s[i];
            memcpy(d + 4 * i, &w, 4);
        }
        for (int i = words * 4; i < cols; i++)
            d[i] = row[i];
    }
    return n;
}

#else /* !PLATFORM_T31 */

int hal_isp_get_motion_map_info(void *ctx, rss_isp_motion_map_info_t *info)
{
    (void)ctx;
    (void)info;
    return RSS_ERR_NOTSUP;
}

int hal_isp_read_motion_map(void *ctx, uint8_t *dst, int size)
{
    (void)ctx;
    (void)dst;
    (void)size;
    return RSS_ERR_NOTSUP;
}

#endif
