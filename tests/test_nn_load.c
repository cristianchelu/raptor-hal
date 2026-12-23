/*
 * test_nn_load.c -- hal_nn_load over two backends, one that fails half-way
 *
 * The real src/hal_nn.c with stand-ins for the backends it lists: the first
 * fills in rss_nn_t and then refuses the file, the second reports how the
 * struct reached it.
 *
 * Copyright (C) 2026 Thingino Project
 * SPDX-License-Identifier: MIT
 */

#include <string.h>

#include "greatest.h"
#include "hal_nn_internal.h"

static int first_accepts, second_saw_clean, second_nout, freed;
static int first_ctx, second_ctx;

static int first_load(struct rss_nn *nn, const char *path)
{
    (void)path;
    nn->nin = 2;
    nn->nout = 3;
    nn->ctx = &first_ctx;
    hal_nn_tensor_set(&nn->in[1], "stale", RSS_NN_U8, 8, 8, 3);
    hal_nn_tensor_set(&nn->out[2], "stale", RSS_NN_F32, 1, 1, 8);
    return first_accepts ? RSS_OK : RSS_ERR;
}

static int second_load(struct rss_nn *nn, const char *path)
{
    static const struct rss_nn zero;

    (void)path;
    second_saw_clean = !memcmp(nn, &zero, sizeof(zero));
    hal_nn_tensor_set(&nn->in[0], "image", RSS_NN_U8, 4, 4, 3);
    hal_nn_tensor_set(&nn->out[0], "head0", RSS_NN_F32, 1, 1, 8);
    nn->nin = 1;
    nn->nout = second_nout;
    nn->ctx = &second_ctx;
    return RSS_OK;
}

static int run(void *ctx, const void *const *in, const void **out)
{
    (void)in;
    out[0] = ctx;
    return RSS_OK;
}

static void count_free(void *ctx)
{
    freed += ctx == &second_ctx ? 1 : 100;
}

const hal_nn_backend_t hal_nn_ogx = {"first", first_load, run, count_free};
const hal_nn_backend_t hal_nn_ojzdl = {"second", second_load, run, count_free};

static void setup(void *arg)
{
    (void)arg;
    first_accepts = second_saw_clean = freed = 0;
    second_nout = 1;
}

TEST next_backend_starts_clean(void)
{
    const void *in[1] = {"x"}, *out[1] = {NULL};
    rss_nn_tensor_t t[2];
    rss_nn_t *nn = hal_nn_load("m");

    ASSERT(nn != NULL);
    ASSERT(second_saw_clean);
    ASSERT_STR_EQ("second", hal_nn_backend(nn));
    ASSERT_EQ(1, hal_nn_inputs(nn, t, 2));
    ASSERT_EQ(1, hal_nn_outputs(nn, t, 2));
    ASSERT_EQ(RSS_OK, hal_nn_run(nn, in, out));
    ASSERT_EQ(&second_ctx, out[0]);
    hal_nn_free(nn);
    ASSERT_EQ(1, freed);
    PASS();
}

TEST first_that_loads_wins(void)
{
    first_accepts = 1;
    rss_nn_t *nn = hal_nn_load("m");

    ASSERT(nn != NULL);
    ASSERT_STR_EQ("first", hal_nn_backend(nn));
    hal_nn_free(nn);
    ASSERT_EQ(100, freed);
    PASS();
}

TEST bad_counts_are_freed_and_refused(void)
{
    second_nout = HAL_NN_MAX_IO + 1;
    ASSERT_EQ(NULL, hal_nn_load("m"));
    ASSERT_EQ(1, freed);
    PASS();
}

GREATEST_MAIN_DEFS();

int main(int argc, char **argv)
{
    GREATEST_MAIN_BEGIN();
    SET_SETUP(setup, NULL);
    RUN_TEST(next_backend_starts_clean);
    RUN_TEST(first_that_loads_wins);
    RUN_TEST(bad_counts_are_freed_and_refused);
    GREATEST_MAIN_END();
}
