"""Exact results of the integer network: reference.py DRIVE.npz reference.npz. DRIVE: a drive file of ../export_images.py: its first frame counts.

openpilot's tests/npu_layers.py compares the DSP with them. The car stands still: both images of a camera are the same.
"""

import sys
import numpy as np
import torch
import torch.nn.functional as F
import sim
from images import controls
from policy import IntPolicy
from sim import mul15, run, sat


def encodings(m, t, desire, traffic, action_t):
  E = torch.stack([desire[:, i : i + 25].flatten(1) for i in range(9)], 1)
  E = m.linear(t + 'desire_encoder.net.2', F.silu(m.linear(t + 'desire_encoder.net.0', E)))
  for k, v in (('traffic_encoder', traffic), ('action_t_encoder', action_t)):
    E = E + m.linear(f'{t}{k}.net.2', F.silu(m.linear(f'{t}{k}.net.0', v)))[:, None]
  return E


def main(source, path):
  load = lambda name: torch.load(name, map_location='cpu', weights_only=False)
  L, P = load('vision.pt'), load('policy.pt')
  sim.EXACT = True
  out = {}
  image = np.load(source)['planes'][0]
  x = torch.from_numpy(np.stack([image, image], 1).reshape(1, 24, 128, 256))
  out['pixels'] = image

  def tap(k, v):
    if (
      k.startswith(('stem', 'down', 'features'))
      or k.endswith('x')
      or k in ('stages.2.blocks.0.n', 'stages.2.blocks.0.h', 'stages.3.blocks.0.n', 'stages.3.blocks.0.h')
    ):
      out[k] = v[0].numpy().astype(np.int16)

  m = IntPolicy('weights.pt', 'cpu').use(P)
  for k, v in load('heads.pt').items():
    m.w[k + '.weight'], m.w[k + '.bias'] = v['q'] * v['r'][:, None] / v['s'], m.w.get(k + '.bias', 0) + v['bias']
  c = controls(1, 'cpu')
  d = torch.round(run(L, x, 'cpu', tap) / P['feature_step'])[0]
  states = []
  for side in ('off_policy', 'on_policy'):
    t = side + '.temporal_summarizer.'
    mlps = lambda q: P[t + 'mlp2'].run(P[t + 'mlp1'].run(q))
    s = torch.cat([mlps(torch.zeros(1, 1, 512)).repeat(1, 256, 1), mlps(d[None])], 1)
    sx = P[t + 'step']  # eight empty frames
    q = sat(sat(mul15(s, P[t + 'scale']) + P[t + 'pos']) + torch.round(encodings(m, t, *c) / sx).repeat_interleave(32, 1)).float()
    out[side + '.in'] = q[0].numpy().astype(np.int16)
    for i in range(4):
      for k, layer in enumerate(('attention', 'mlp')):
        a = P[f'{t}transformer.layers.{i}.{layer}']
        q = a.run(q) if k else a.run(q, i == 3)
        out[f'{side}.{2 * i + k}'] = q[0].numpy().astype(np.int16)
    states.append(q[:, -1] * sx)
  it = iter(states)
  m.temporal = lambda *a: next(it)
  f = torch.zeros(1, 9, 32, 512)
  f[:, -1] = d * P['feature_step']
  out['outputs'] = m.policy(f, *c)[0].numpy()
  np.savez_compressed(path, **out)
  print(len(out), 'tensors')


if __name__ == '__main__':
  with torch.no_grad():
    main(*sys.argv[1:])
