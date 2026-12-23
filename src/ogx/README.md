# OGX (vendored)

Open runtime for `.ogx` models (converted from ONNX), the second backend behind `include/raptor_hal_nn.h`
(`src/hal_nn_ogx.c`, `OGX=1` together with `OJZDL=1`, T31 only).

- Copied from cristianchelu/thingino-ai branch `models/rv-e90-384x224`, commit `9ec267c`; `../ojzdl` is at the same commit.
- It shares the MXU2 kernels and the frame resize in `../ojzdl`: keep both folders at the same upstream commit.
- `nnaeng.c` / `nnacpu.c` are the CPU executor and the T41 engine's front; the T41 backend itself is not in this folder.

Upstream source, converter, tests and format: Small6oy/thingino-ai, `tools/ogx/`, `tools/onna/`, `tools/onnx2ogx/`,
`docs/ogx.md`. Files here are copied unchanged from there; change them there first.

Host test in this repo: `make -C tests test` runs `tests/test_ogx.c`, a small random-weight model against the
converter's NumPy executor, byte for byte.

Licence: MIT (SPDX header in each file); Copyright (C) 2026 Thingino Project.
