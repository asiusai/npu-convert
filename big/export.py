"""Write big.safetensors, the quantized big driving model: export.py big_driving_tinygrad.pkl FOLDER

Needs weights.pt, vision.pt, policy.pt and heads.pt. FOLDER is openpilot/selfdrive/npu/models.
Each tensor is a quantized value of one layer, under the layer name, in natural order: matrices (outputs, inputs),
depthwise filters (channels, rows, columns), one value per channel or per tile of 32 channels.
The file has no DSP memory layout. tinygrad (extra/hexagon/big_layout.py) packs it for the DSP program.

Tensors of a layer NAME:
  matrix      NAME.weight int8 (outputs, inputs), or int16 for two passes; NAME.exponent, NAME.mantissa: output scale
              2^(exponent-24) (1 + mantissa/1024) per row; NAME.bias, and NAME.bias_low for two passes. A wide matrix
              has twice the inputs: the codes, then the codes / 256.
  depthwise   NAME.weight int16 (channels, 7, 7), NAME.bias, NAME.shift
  norm        NAME.stat_weight, NAME.offset_weight (per channel), NAME.eps, NAME.gain, NAME.offset, NAME.center, NAME.shift
  gelu        NAME.shift, NAME.limit, NAME.size (per tile of 32 channels), NAME.scale, NAME.zero (per channel)
  narrow      NAME.weight int8 (outputs, inputs), NAME.step, NAME.bias: the 8-bit output networks
  final       NAME.weight int16 (outputs, inputs), NAME.step, NAME.bias: the 16-bit output layers
"""

import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
import compile_npu as npu
import modelfile
import sim
from model import BLOCKS, SLICES

FORMAT = '2'
n = lambda x: x.detach().cpu().double().numpy() if torch.is_tensor(x) else np.asarray(x, np.float64)


def integral(x, dtype):
  """Integer tensor of values that must already be integers"""
  x = n(x)
  if not np.array_equal(x, np.round(x)) or x.min() < np.iinfo(dtype).min or x.max() > np.iinfo(dtype).max:
    raise ValueError(f'values do not fit in {np.dtype(dtype).name}')
  return x.astype(dtype)


def f32(x):
  return np.asarray(n(x), np.float32)


class File:
  def __init__(self):
    self.tensors = {}

  def add(self, name, value):
    assert name not in self.tensors, name
    self.tensors[name] = np.array(value, order="C")

  def matrix(self, name, L):
    if hasattr(L, 'hi'):  # two passes: 16-bit weights = 256 high + low
      self.add(name + '.weight', integral(n(L.hi) * 256 + n(L.lo), np.int16))
      self.add(name + '.bias', integral(L.bh, np.int32))
      self.add(name + '.bias_low', integral(L.bl, np.int32))
    else:
      self.add(name + '.weight', integral(L.q, np.int8))
      self.add(name + '.bias', integral(L.b, np.int32))
    self.add(name + '.exponent', integral(L.e, np.int8))
    self.add(name + '.mantissa', integral(L.m, np.int16))

  def norm(self, name, m):
    self.add(name + '.stat_weight', integral(m.f, np.int16))
    self.add(name + '.offset_weight', integral(m.I, np.int16))
    for key, value in (('eps', m.eps), ('gain', m.kg), ('offset', m.km), ('center', m.center)):
      self.add(f'{name}.{key}', f32(value))
    self.add(name + '.shift', np.int32(m.R))

  def gelu(self, name, g):
    for key in ('shift', 'limit', 'size'):
      self.add(f'{name}.{key}', integral(n(getattr(g, key))[::32], np.int32))
    self.add(name + '.scale', integral(g.scale, np.int16))
    self.add(name + '.zero', integral(g.zero, np.int32))

  def depthwise(self, name, d):
    self.add(name + '.weight', integral(d.q, np.int16))
    self.add(name + '.bias', integral(d.bias, np.int32))
    self.add(name + '.shift', integral(d.shift, np.int32))

  def narrow(self, name, h):
    self.add(name + '.weight', integral(h['q'], np.int8))
    self.add(name + '.step', f32(h['r']))
    self.add(name + '.bias', f32(h['bias']))

  def final(self, name, w, bias):
    """16-bit weights, one step per row"""
    step = np.maximum(np.abs(w).max(1), 1e-12) / 32639
    self.add(name + '.weight', integral(np.round(w / step[:, None]), np.int16))
    self.add(name + '.step', step.astype(np.float32))
    self.add(name + '.bias', bias.astype(np.float32))


def vision(f, L):
  f.add('gelu_tables', integral(torch.cat([sim.gelu_table(sim.gelu_tanh_h), L['stages.0.blocks.0.gelu'].table.cpu()]), np.int16))
  f.norm('stem.1', L['stem.1'])
  (a, b), _ = L['stem.x']
  f.add('stem.x.gain', integral(a, np.int32))
  f.add('stem.x.bias', integral(b, np.int32))
  f.matrix('stem.0', L['stem.0'])
  for s, b in BLOCKS:
    if b == 0 and s:
      f.norm(f'stages.{s}.downsample.0', L[f'stages.{s}.downsample.0'])
      f.matrix(f'stages.{s}.downsample.1', L[f'stages.{s}.downsample.1'])
    t = f'stages.{s}.blocks.{b}.'
    f.gelu(t + 'gelu', L[t + 'gelu'])
    f.norm(t + 'norm', L[t + 'norm'])
    f.depthwise(t + 'conv_dw', L[t + 'conv_dw'])
    for k in ('fc1', 'fc2'):
      f.matrix(f'{t}mlp.{k}', L[f'{t}mlp.{k}'])
  f.norm('head.norm', L['head.norm'])
  f.matrix('head.fc', L['head.fc'])


def policy(f, P, w, heads):
  """P: layers of policy.py. w: weights in floating point. heads: the 8-bit output networks of heads.py"""
  W = lambda k: w[k].double().cpu().numpy()
  f.add('feature_step', f32(P['feature_step']))
  f.add('softmax_exp', integral(P['off_policy.temporal_summarizer.transformer.layers.0.attention'].T, np.int16))
  for name, h in (('curves.gelu_tanh', npu.gelu_tanh), ('curves.silu', lambda u: u / (1 + np.exp(u)))):
    table, limit, unit = npu.curve_values(h, 16.0 if 'silu' in name else 6.0)
    f.add(name + '.table', integral(table, np.int16))
    f.add(name + '.range', np.array([limit, unit], np.float32))
  z = torch.zeros(1, 1, 512)
  for side in ('off_policy', 'on_policy'):
    t = side + '.temporal_summarizer.'
    for mlp in ('mlp1', 'mlp2'):
      L = P[t + mlp]
      f.norm(f'{t}{mlp}.norm', L.norm)
      f.gelu(f'{t}{mlp}.gelu', L.gelu)
      f.matrix(f'{t}{mlp}.fc', L.fc)
      f.matrix(f'{t}{mlp}.proj', L.proj)
    f.add(t + 'step', f32(P[t + 'step']))
    f.add(t + 'scale', integral(P[t + 'scale'], np.int16))
    f.add(t + 'pos', integral(n(P[t + 'pos']).reshape(9, 32, 512), np.int16))  # frame, site, channel
    f.add(t + 'history_start', integral(n(P[t + 'mlp2'].run(P[t + 'mlp1'].run(z)))[0, 0], np.int16))
    for k in ('desire_encoder', 'traffic_encoder', 'action_t_encoder'):
      for p in ('net.0.weight', 'net.0.bias', 'net.2.weight'):
        f.add(f'{t}{k}.{p}', f32(W(f'{t}{k}.{p}')))
    for i in range(4):
      name = f'{t}transformer.layers.{i}.attention'
      a = P[name]
      f.norm(name + '.norm', a.norm)
      for key, value in (('score_exponent', a.e), ('score_mantissa', a.m), ('score_bias', a.b), ('softmax_shift', a.shift)):
        f.add(f'{name}.{key}', integral(value, np.int32))
      for key, q in (('q_norm', a.qn), ('k_norm', a.kn)):
        f.add(f'{name}.{key}.eps', f32(q.eps))
        f.add(f'{name}.{key}.gain', f32(q.kg))
        f.add(f'{name}.{key}.shift', np.int32(q.R))
        f.add(f'{name}.{key}.stat_weight', integral(q.f, np.int16))
        f.add(f'{name}.{key}.bias', integral(q.B, np.int16))
      f.matrix(name + '.attn', a.attn)
      f.matrix(name + '.proj', a.proj)
      m = P[f'{t}transformer.layers.{i}.mlp']
      name = f'{t}transformer.layers.{i}.mlp'
      f.norm(name + '.norm', m.norm)
      f.gelu(name + '.gelu', m.gelu)
      f.matrix(name + '.fc', m.fc)
      f.matrix(name + '.proj', m.proj)

  # output networks: c_fc and c_proj have 8 bits. The norm takes the input scale of c_fc, c_proj its own.
  nets = ['point_policy.summarizer.mlp1', 'point_policy.summarizer.mlp2', 'point_policy.hydra.head_mlp.pose',
          *(f'off_policy.temporal_hydra.head_mlp.{k}' for k in ('plan', 'lead', 'lead_prob', 'desire_state')), 'on_policy.temporal_hydra.head_mlp.action']
  for name in nets:
    a, b = heads[name + '.c_fc'], heads[name + '.c_proj']
    f.add(name + '.norm.weight', f32(W(name + '.norm.weight') / n(a['s'])))
    f.add(name + '.norm.bias', f32(W(name + '.norm.bias') / n(a['s'])))
    f.add(name + '.c_proj.input_scale', f32(1 / n(b['s'])))
    f.narrow(name + '.c_fc', a)
    f.narrow(name + '.c_proj', b)
  finals = [f'point_policy.hydra.final_layer.{k}' for k in ('lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'wide_from_device_euler',
                                                              'road_transform', 'pose')]
  finals += [f'off_policy.temporal_hydra.final_layer.{k}' for k in ('plan', 'lead', 'lead_prob', 'desire_state')] + ['on_policy.temporal_hydra.final_layer.action']
  for name in finals:
    f.final(name, W(name + '.weight'), W(name + '.bias'))
  for name in ('point_policy.hydra.scale_layer.pose', 'off_policy.temporal_hydra.scale_layer.plan', 'off_policy.temporal_hydra.scale_layer.lead',
               'on_policy.temporal_hydra.scale_layer.action'):
    f.add(name + '.scale', f32(W(name + '.scale')))


def main(source, folder):
  load = lambda name: torch.load(name, map_location='cpu', weights_only=False)
  V, P = load('vision.pt'), load('policy.pt')
  if not torch.allclose(V['feature_step'], P['feature_step'], rtol=1e-6):
    raise ValueError('vision.pt and policy.pt do not belong together')
  f = File()
  vision(f, V)
  policy(f, P, load('weights.pt'), load('heads.pt'))
  meta = {'format': FORMAT, 'kind': 'big', 'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(),
          'output_slices': {k: list(v) for k, v in SLICES.items()}}
  path = Path(folder) / 'big.safetensors'
  modelfile.write(path, f.tensors, meta)
  print(f'{path}: {len(f.tensors)} tensors, {path.stat().st_size / 2**20:.1f} MiB')


if __name__ == '__main__':
  main(*sys.argv[1:])
