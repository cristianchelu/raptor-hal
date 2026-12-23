#!/usr/bin/env python3
# Copyright (C) 2026 Thingino Project
# SPDX-License-Identifier: MIT
"""Write tiny.ogx, tiny.yuv, tiny.ref.f32 and tiny_boxes.h, the OGX host test's model, input and expected results.

tiny.ogx is a small anchor-free detector with seeded random weights (first 4x4 conv, dense 3x3 convs, upsample + blur, concat, two
heads at strides 16 and 32, 3 classes) on a 96x64 YUV input. It contains no trained or third-party weights.
tiny.ref.f32 is the converter's NumPy executor on tiny.yuv (both heads, HWC), and tiny_boxes.h a NumPy decode of those heads, so the test
checks the C runtime and the C decode against independent code.

  python3 gen_tiny.py THINGINO_AI/tools OUTDIR        (needs that repository's tools/onnx2ogx/requirements.txt)
"""
import os, subprocess, sys, tempfile
import numpy as np

tools, out = sys.argv[1], sys.argv[2]
sys.path[:0] = [os.path.join(tools, 'onnx2ogx')]
import onnx
import ogx, rv_onnx, decl_test
from PIL import Image

W, H, NC = 96, 64, 3
rng = np.random.default_rng(20261223)
steps, arrays, at = [], [], 0


def conv(i, o, cin, cout, k, s, p, relu=True, head=False):
    global at
    w = rng.normal(0, 1.2 / np.sqrt(cin * k * k), (cout, cin, k, k)).astype(np.float32)
    b = rng.normal(0.1, 0.1, cout).astype(np.float32)
    if head:
        w *= 3
        b[1:5] += 1
    steps.append(dict(op='conv', out=o, k=k, s=s, p=p, cin=cin, cout=cout, relu=relu, w=at, b=at + w.size, **{'in': [i]}))
    arrays.extend((w.ravel(), b))
    at += w.size + b.size


conv(0, 1, 3, 16, 4, 4, 0)
conv(1, 2, 16, 32, 3, 2, 1)
conv(2, 3, 32, 32, 3, 2, 1)       # stride 16
conv(3, 4, 32, 32, 3, 2, 1)       # stride 32
steps.append({'op': 'up2', 'in': [4], 'out': 5})
steps.append({'op': 'cat', 'in': [3, 5], 'out': 6})
conv(6, 7, 64, 32, 3, 1, 1)
conv(7, 8, 32, 5 + NC, 1, 1, 0, False, True)
conv(4, 9, 32, 5 + NC, 1, 1, 0, False, True)
g = dict(net='tiny', steps=steps, outputs=[8, 9], strides=[16, 32], inputs=3)
m = rv_onnx.build(g, np.concatenate(arrays), W, H, True, True)
with tempfile.TemporaryDirectory() as t:
    onnx.save(m, t + '/m.onnx')
    os.mkdir(t + '/cal')
    imgs = [np.kron(rng.integers(0, 256, (H // 8, W // 8, 3)), np.ones((8, 8, 1))).astype(np.uint8) for _ in range(8)]
    for i, im in enumerate(imgs):
        Image.fromarray(im).save(t + '/cal/%d.png' % i)
    subprocess.run([sys.executable, os.path.join(tools, 'onnx2ogx/convert.py'), t + '/m.onnx', out + '/tiny.ogx', '--cal', t + '/cal', '--eval', t + '/cal',
                    '--check', '2', '--strict', '--target', 't31'], check=True, env=dict(os.environ, OGX_NOGRAY='1'), stdout=subprocess.DEVNULL)
model = ogx.read(out + '/tiny.ogx')
r = ogx.run(model, {0: imgs[0]})
heads = [np.asarray(r[i], np.float32) for i, x in enumerate(model.tensors) if x.flags & 2]
imgs[0].tofile(out + '/tiny.yuv')
np.concatenate([h.ravel() for h in heads]).astype('<f4').tofile(out + '/tiny.ref.f32')
b, s, c = decl_test.decode(heads, (16, 32), NC, 0.3, 0.5)
assert 3 <= len(b) <= 40, len(b)
with open(out + '/tiny_boxes.h', 'w') as f:
    f.write('/* made by gen_tiny.py: conf 0.3, nms 0.5, model input pixels: x1, y1, x2, y2, score, class */\nstatic const float tiny_boxes[][6] = {\n')
    for bb, ss, cc in zip(b, s, c):
        f.write('    {%.5ff, %.5ff, %.5ff, %.5ff, %.6ff, %d},\n' % (*bb, ss, cc))
    f.write('};\n')
print(len(b), 'boxes', [h.shape for h in heads], os.path.getsize(out + '/tiny.ogx'), 'bytes')
