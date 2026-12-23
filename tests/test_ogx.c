/*
 * test_ogx.c -- the OGX backend (OGX=1) and the anchor-free decode
 *
 * ogx/tiny.ogx: a small random-weight detector with a YUV input and two
 * ltrb heads (ogx/gen_tiny.py). Expected heads and boxes come from the
 * converter's NumPy executor and a NumPy decode. The host build runs the
 * portable C executor; the T31's MXU2 kernels give the same bytes
 * (thingino-ai tools/ogx/mx2test.c, tools/onnx2ogx/gate.sh).
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "greatest.h"
#include "log_capture.h"
#include "raptor_hal_nn.h"
#include "ogx/tiny_boxes.h"

#define DIR "ogx/"
#define NBOX (int)(sizeof(tiny_boxes) / sizeof(tiny_boxes[0]))

static void *slurp(const char *path, size_t len)
{
    FILE *f = fopen(path, "rb");
    void *b = malloc(len + 1);

    if (!f || !b || fread(b, 1, len + 1, f) != len) { /* exactly len bytes */
        free(b);
        b = NULL;
    }
    if (f)
        fclose(f);
    return b;
}

static rss_ivs_jzdl_param_t param(int nc)
{
    rss_ivs_jzdl_param_t p = {0};

    p.num_classes = nc;
    p.conf_threshold = 0.3f;
    p.nms_threshold = 0.5f;
    return p;
}

TEST tiny_model_heads_and_boxes(void)
{
    rss_nn_t *nn = hal_nn_load(DIR "tiny.ogx");
    rss_nn_tensor_t in, t[8];
    const void *out[8], *x[1];

    ASSERT(nn != NULL);
    ASSERT_STR_EQ("ogx", hal_nn_backend(nn));
    ASSERT_EQ(1, hal_nn_inputs(nn, &in, 1));
    ASSERT_STR_EQ("yuv", in.name);
    ASSERT_EQ(RSS_NN_U8, in.dtype);
    ASSERT_EQ(64, in.dims[0]);
    ASSERT_EQ(96, in.dims[1]);
    ASSERT_EQ(3, in.dims[2]);
    ASSERT_EQ(2, hal_nn_outputs(nn, t, 8));
    ASSERT_STR_EQ("ltrb16", t[0].name);
    ASSERT_STR_EQ("ltrb32", t[1].name);

    x[0] = slurp(DIR "tiny.yuv", in.bytes);
    float *ref = slurp(DIR "tiny.ref.f32", t[0].bytes + t[1].bytes);
    ASSERT(x[0] && ref);
    for (int i = 0; i < 2; i++) { /* a second run gives the same */
        ASSERT_EQ(RSS_OK, hal_nn_run(nn, x, out));
        ASSERT_MEM_EQ(ref, out[0], t[0].bytes);
        ASSERT_MEM_EQ((char *)ref + t[0].bytes, out[1], t[1].bytes);
    }

    rss_ivs_jzdl_param_t p = param(3);
    rss_ivs_detect_result_t r;
    rss_nn_yolo_t *y = hal_nn_yolo_create(&p, &in, t, 2);
    ASSERT(y != NULL);
    /* a frame ten times the input: sub-pixel differences would show */
    ASSERT_EQ(RSS_OK, hal_nn_yolo_decode(y, out, 960, 640, &r));
    ASSERT_EQ(NBOX < RSS_IVS_MAX_DETECTIONS ? NBOX : RSS_IVS_MAX_DETECTIONS, r.count);
    for (int i = 0; i < r.count; i++) {
        const float *b = tiny_boxes[i];
        const int got[4] = {r.detections[i].box.p0_x, r.detections[i].box.p0_y,
                            r.detections[i].box.p1_x, r.detections[i].box.p1_y};

        ASSERT_EQ((int)b[5], r.detections[i].class_id);
        ASSERT_IN_RANGE(b[4], r.detections[i].confidence, 1e-5f);
        for (int k = 0; k < 4; k++)
            ASSERT_IN_RANGE(fminf(fmaxf(b[k] * 10.0f, 0.0f), k & 1 ? 639.0f : 959.0f),
                            (float)got[k], 1.01f);
    }
    hal_nn_yolo_free(y);
    hal_nn_free(nn);
    free(ref);
    free((void *)x[0]);
    PASS();
}

TEST ltrb_heads_need_their_name_and_channels(void)
{
    rss_nn_tensor_t in = {.name = "yuv", .dtype = RSS_NN_U8, .rank = 3, .dims = {64, 96, 3}};
    rss_nn_tensor_t t[2] = {{.name = "ltrb16", .dtype = RSS_NN_F32, .rank = 3, .dims = {4, 6, 8}},
                            {.name = "ltrb32", .dtype = RSS_NN_F32, .rank = 3, .dims = {2, 3, 8}}};
    rss_ivs_jzdl_param_t p = param(3), p4 = param(4);
    rss_nn_yolo_t *y = hal_nn_yolo_create(&p, &in, t, 2);

    ASSERT(y != NULL);
    hal_nn_yolo_free(y);
    /* another class count */
    ASSERT_EQ(NULL, hal_nn_yolo_create(&p4, &in, t, 2));
    /* one head of each kind */
    strcpy(t[1].name, "head1");
    ASSERT_EQ(NULL, hal_nn_yolo_create(&p, &in, t, 2));
    /* 5 + 3 channels without the name: not a 3-anchor head either */
    strcpy(t[0].name, "head0");
    ASSERT_EQ(NULL, hal_nn_yolo_create(&p, &in, t, 2));
    PASS();
}

TEST ltrb_bad_values_dropped(void)
{
    rss_nn_tensor_t in = {.name = "yuv", .dtype = RSS_NN_U8, .rank = 3, .dims = {64, 96, 3}};
    rss_nn_tensor_t t = {.name = "ltrb32", .dtype = RSS_NN_F32, .rank = 3, .dims = {2, 3, 8}};
    rss_ivs_jzdl_param_t p = param(3);
    rss_nn_yolo_t *y = hal_nn_yolo_create(&p, &in, &t, 1);
    rss_ivs_detect_result_t r;
    float h[2 * 3 * 8];
    const void *d[1] = {h};

    ASSERT(y != NULL);
    for (int i = 0; i < 6; i++) {
        float c[8] = {5, 0, 0, 0, 0, -9, 5, -9};

        memcpy(h + 8 * i, c, sizeof(c));
    }
    h[0] = NAN;      /* objectness */
    h[8 + 6] = NAN;  /* class score */
    h[16 + 1] = NAN; /* a side */
    h[24 + 3] = INFINITY;
    h[32 + 0] = -9.0f; /* below the threshold */
    ASSERT_EQ(RSS_OK, hal_nn_yolo_decode(y, d, 96, 64, &r));
    ASSERT_EQ(1, r.count);
    ASSERT_EQ(1, r.detections[0].class_id);
    /* cell (2, 1): centre 80, 48; every side softplus(0) * 32 = 22.18 */
    ASSERT_EQ(57, r.detections[0].box.p0_x);
    ASSERT_EQ(25, r.detections[0].box.p0_y);
    ASSERT_EQ(95, r.detections[0].box.p1_x);
    ASSERT_EQ(63, r.detections[0].box.p1_y);
    hal_nn_yolo_free(y);
    PASS();
}

/* tiny.ogx with one 32-bit word changed (or cut short), loaded from a file */
static rss_nn_t *load_damaged(size_t off, uint32_t val, size_t cut)
{
    static uint8_t b[1 << 17];
    char tmp[] = "/tmp/ogx-test-XXXXXX";
    FILE *f = fopen(DIR "tiny.ogx", "rb");
    size_t n = f ? fread(b, 1, sizeof(b), f) : 0;
    int fd = mkstemp(tmp);
    rss_nn_t *nn = NULL;

    if (f)
        fclose(f);
    if (fd < 0 || n <= off + 4)
        return NULL;
    memcpy(b + off, &val, 4);
    f = fdopen(fd, "wb");
    if (f) {
        fwrite(b, 1, cut ? cut : n, f);
        fclose(f);
        nn = hal_nn_load(tmp);
    }
    remove(tmp);
    return nn;
}

TEST damaged_models_refused(void)
{
    /* the file: a 64-byte header, 96 bytes per tensor, 128 per op (docs/ogx-format.md) */
    enum { NT = 11, OPS = 64 + NT * 96, OP = 128, UP = 4 }; /* op 4: the upsample */
    const struct {
        size_t off;
        uint32_t val;
    } bad[] = {
        {OPS + UP * OP, 4},              /* another op type than its shapes allow */
        {OPS + UP * OP + 12, 0x100000},  /* input tensor out of range */
        {OPS + UP * OP + 88, 3},         /* upsample x3 */
        {OPS + 1 * OP + 48, 0},          /* conv stride 0 */
        {OPS + 1 * OP + 88, 0x7fffffff}, /* conv extra padding */
        {64 + 2 * 96 + 40, 7},           /* a tensor's height */
        {8, 1000000},                    /* tensor count */
    };
    rss_nn_t *nn = load_damaged(4, 1, 0); /* the version word as it is: loads */

    ASSERT(nn != NULL);
    hal_nn_free(nn);
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        ASSERT_EQ(NULL, load_damaged(bad[i].off, bad[i].val, 0));
    ASSERT_EQ(NULL, load_damaged(4, 1, 5000)); /* cut short */
    PASS();
}

/* the detector as rvd calls it: a YUV model gets the frame's YUV, not RGB */
TEST detector_feeds_yuv_to_a_yuv_model(void)
{
    enum { W = 192, H = 128 };
    static uint8_t nv12[W * H * 3 / 2], in[96 * 64 * 3];
    rss_ivs_jzdl_param_t p = param(3);
    rss_ivs_detect_result_t got, want, rgb;
    rss_nn_tensor_t ti, t[2];
    const void *x[1] = {in}, *out[2];

    for (int i = 0; i < (int)sizeof(nv12); i++) /* blocks, strong colours */
        nv12[i] = (uint8_t)((i / 24 * 53 + i / W / 16 * 97) & 0xff);
    snprintf(p.model_path, sizeof(p.model_path), "%s", DIR "tiny.ogx");
    p.width = W;
    p.height = H;
    void *d = hal_jzdl_create(&p);
    ASSERT(d != NULL);
    ASSERT_EQ(RSS_OK, hal_jzdl_detect(d, nv12, &got));
    hal_jzdl_destroy(d);

    rss_nn_t *nn = hal_nn_load(DIR "tiny.ogx");
    rss_nn_resize_t *r = hal_nn_resize_create(W, H, 96, 64);
    ASSERT(nn && r);
    hal_nn_inputs(nn, &ti, 1);
    hal_nn_outputs(nn, t, 2);
    rss_nn_yolo_t *y = hal_nn_yolo_create(&p, &ti, t, 2);
    ASSERT(y != NULL);
    memset(&want, 0, sizeof(want));
    memset(&rgb, 0, sizeof(rgb));
    ASSERT_EQ(RSS_OK, hal_nn_resize_nv12_yuv(r, nv12, in));
    ASSERT_EQ(RSS_OK, hal_nn_run(nn, x, out));
    ASSERT_EQ(RSS_OK, hal_nn_yolo_decode(y, out, W, H, &want));
    ASSERT_EQ(RSS_OK, hal_nn_resize_nv12(r, nv12, in));
    ASSERT_EQ(RSS_OK, hal_nn_run(nn, x, out));
    ASSERT_EQ(RSS_OK, hal_nn_yolo_decode(y, out, W, H, &rgb));
    ASSERT(want.count > 0);
    ASSERT_EQ(want.count, got.count);
    ASSERT_MEM_EQ(want.detections, got.detections, want.count * sizeof(want.detections[0]));
    ASSERT(rgb.count != want.count ||
           memcmp(rgb.detections, want.detections, want.count * sizeof(want.detections[0])));
    hal_nn_yolo_free(y);
    hal_nn_resize_free(r);
    hal_nn_free(nn);
    PASS();
}

TEST yuv_input_is_the_frame_interleaved(void)
{
    enum { W = 32, H = 16 };
    uint8_t nv12[W * H * 3 / 2], yuv[W * H * 3];
    rss_nn_resize_t *r = hal_nn_resize_create(W, H, W, H);

    ASSERT(r != NULL);
    for (int i = 0; i < (int)sizeof(nv12); i++)
        nv12[i] = (uint8_t)(i * 37 + i / 7);
    ASSERT_EQ(RSS_OK, hal_nn_resize_nv12_yuv(r, nv12, yuv));
    ASSERT_EQ(RSS_ERR_INVAL, hal_nn_resize_nv12_yuv(r, NULL, yuv));
    /* same size: within the resize's own rounding of 1 */
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            const uint8_t *uv = nv12 + W * H + (y / 2) * W + (x & ~1), *p = yuv + 3 * (y * W + x);

            ASSERT_IN_RANGE(nv12[y * W + x], p[0], 1);
            ASSERT_IN_RANGE(uv[0], p[1], 1);
            ASSERT_IN_RANGE(uv[1], p[2], 1);
        }
    hal_nn_resize_free(r);
    PASS();
}

SUITE(ogx_suite)
{
    RUN_TEST(tiny_model_heads_and_boxes);
    RUN_TEST(ltrb_heads_need_their_name_and_channels);
    RUN_TEST(ltrb_bad_values_dropped);
    RUN_TEST(damaged_models_refused);
    RUN_TEST(detector_feeds_yuv_to_a_yuv_model);
    RUN_TEST(yuv_input_is_the_frame_interleaved);
}
