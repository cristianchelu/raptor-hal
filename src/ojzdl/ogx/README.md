# OGX (vendored)

Open runtime for `.ogx` models (converted from ONNX), the second backend behind `include/raptor_hal_nn.h`
(`src/hal_nn_ogx.c`, `OGX=1` together with `OJZDL=1`, T31 only).

- From thingino-ai commit `9412714` (Small6oy/thingino-ai#122), like the files in `..`, whose MXU2 kernels it uses: keep both
  at the same commit.
- `nnaeng.c` / `nnacpu.c` are the CPU executor and the T41 engine's front; the T41 backend itself is not in this folder.

Upstream source, converter, tests and format: Small6oy/thingino-ai, `tools/ogx/`, `tools/onna/`, `tools/onnx2ogx/`,
`docs/ogx.md`. Files here are copied unchanged from there; change them there first.

Host test in this repo: `make -C tests test` runs `tests/test_ogx.c`, a small random-weight model against the
converter's NumPy executor, byte for byte.

Licence: MIT (SPDX header in each file); Copyright (C) 2026 Thingino Project.
