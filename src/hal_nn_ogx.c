/*
 * hal_nn_ogx.c -- the OGX backend: .ogx models (src/ojzdl/ogx/, converted from
 * ONNX by thingino-ai's tools/onnx2ogx)
 *
 * One image input, H x W x 3 bytes, RGB.
 * Outputs: every output tensor of the model, copied into buffers owned here.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */

#include "hal_nn_internal.h"
#include "ojzdl/ogx/nn.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* the MXU2 where the build has it, else the portable C executor (host tests) */
#ifdef OGX_MXU2
#define OGX_ENGINE "mxu2"
#else
#define OGX_ENGINE "cpu"
#endif

typedef struct {
    struct nn *nn;
    int nout;
    void *buf[HAL_NN_MAX_IO];
} ogx_ctx_t;

static void be_free(void *ctx)
{
    ogx_ctx_t *c = ctx;

    if (!c)
        return;
    nn_free(c->nn);
    for (int i = 0; i < HAL_NN_MAX_IO; i++)
        free(c->buf[i]);
    free(c);
}

/* quiet: another backend's model is not an error */
static int is_ogx(const char *path)
{
    char m[4] = {0};
    FILE *f = fopen(path, "rb");
    size_t n = f ? fread(m, 1, sizeof(m), f) : 0;

    if (f)
        fclose(f);
    return n == sizeof(m) && !memcmp(m, "OGX1", sizeof(m));
}

/* NHWC with N = 1, or HWC */
static int describe(rss_nn_tensor_t *d, const struct nn_tensor *s)
{
    int k = s->rank - 3;

    if ((s->rank != 3 && s->rank != 4) || (k && s->dims[0] != 1) ||
        (s->dtype != NN_U8 && s->dtype != NN_F32))
        return -1;
    hal_nn_tensor_set(d, s->name, s->dtype == NN_F32 ? RSS_NN_F32 : RSS_NN_U8, s->dims[k],
                      s->dims[k + 1], s->dims[k + 2]);
    if (s->dtype == NN_U8) {
        d->scale = s->scale;
        d->zero_point = s->zp;
    }
    return d->bytes == s->bytes ? 0 : -1;
}

static int be_load(struct rss_nn *nn, const char *path)
{
    struct nn_tensor in, out[HAL_NN_MAX_IO];
    ogx_ctx_t *c;
    const void *grey[1];
    void *g;
    int ret;

    if (!is_ogx(path))
        return RSS_ERR;
    if (nn_engine_open(OGX_ENGINE)) {
        HAL_LOG_ERR("NN: OGX engine %s not available", OGX_ENGINE);
        return RSS_ERR;
    }
    c = calloc(1, sizeof(*c));
    if (!c)
        return RSS_ERR;
    c->nn = nn_load(path);
    if (!c->nn) {
        HAL_LOG_ERR("NN: %s: invalid OGX model", path);
        goto fail;
    }
    c->nout = nn_outputs(c->nn, out, HAL_NN_MAX_IO);
    if (nn_inputs(c->nn, &in, 1) != 1 || c->nout < 1 || c->nout > HAL_NN_MAX_IO ||
        describe(&nn->in[0], &in) || nn->in[0].dtype != RSS_NN_U8 || nn->in[0].dims[2] != 3) {
        HAL_LOG_ERR("NN: %s: want one 3-channel image input and 1..%d outputs", path,
                    HAL_NN_MAX_IO);
        goto fail;
    }
    /* some published models take YUV; fed RGB they would give wrong boxes */
    if (!strcmp(nn->in[0].name, "yuv")) {
        HAL_LOG_ERR("NN: %s: YUV input not supported, use the RGB model", path);
        goto fail;
    }
    for (int i = 0; i < c->nout; i++)
        if (describe(&nn->out[i], &out[i]) || posix_memalign(&c->buf[i], 64, nn->out[i].bytes)) {
            HAL_LOG_ERR("NN: %s: output %s not usable", path, out[i].name);
            goto fail;
        }
    /* once on a mid-grey frame, as the ojzdl backend does: a model that cannot
     * run is refused here, not on every frame */
    g = malloc(nn->in[0].bytes);
    if (!g)
        goto fail;
    memset(g, 128, nn->in[0].bytes);
    grey[0] = g;
    ret = nn_run(c->nn, grey, c->buf);
    free(g);
    if (ret) {
        HAL_LOG_ERR("NN: %s: the model does not run", path);
        goto fail;
    }
    nn->nin = 1;
    nn->nout = c->nout;
    nn->ctx = c;
    return RSS_OK;
fail:
    be_free(c);
    return RSS_ERR;
}

static int be_run(void *ctx, const void *const *in, const void **out)
{
    ogx_ctx_t *c = ctx;

    if (nn_run(c->nn, in, c->buf))
        return RSS_ERR;
    for (int i = 0; i < c->nout; i++)
        out[i] = c->buf[i];
    return RSS_OK;
}

const hal_nn_backend_t hal_nn_ogx = {
    .name = "ogx",
    .load = be_load,
    .run = be_run,
    .free = be_free,
};
