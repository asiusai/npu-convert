"""Write the integer network for the DSP program: export.py big_driving_tinygrad.pkl FOLDER

Needs weights.pt, vision.pt, policy.pt and heads.pt. FOLDER is openpilot/selfdrive/npu/models: it gets big.safetensors.
The matrices and the depthwise filters are named tensors in their natural order. Small parameter blocks are stored as the DSP reads them."""

import hashlib, sys
from pathlib import Path
import numpy as np
import torch

sys.path.append(str(Path(__file__).resolve().parents[1]))
import compile_npu as npu
import layout
from layout import halves
import sim
from model import BLOCKS, SLICES

n = lambda x: x.detach().cpu().double().numpy()


def lut_vector(values):
  v, e = np.zeros((32, 2), np.int16), np.arange(64)
  v[(e & 15) + 16 * (e >> 4 & 1), e >> 5] = values
  return v.reshape(-1)


SLOT = 66 << 10    # the memory slot of the output networks in the DSP program


def integral(x, dtype):
  """Integer tensor of values that must already be integers"""
  if not np.array_equal(x, np.round(x)) or x.min() < np.iinfo(dtype).min or x.max() > np.iinfo(dtype).max:
    raise ValueError(f'values do not fit in {np.dtype(dtype).name}')
  return x.astype(dtype)


class File:
  """The named tensors of the model file, the program that puts them in order for the DSP, and the table of the weight chunks"""
  def __init__(self):
    self.tensors, self.program, self.params_size, self.list, self.size, self.second = {}, [], 0, [], 0, []

  def add(self, name, *xs):
    """Parameter blocks, each as the DSP reads it"""
    for i, x in enumerate(xs):
      key = name if len(xs) == 1 else f'{name}.{i}'
      assert key not in self.tensors
      self.tensors[key] = x = np.ascontiguousarray(x)
      self.program.append(('param', key))
      self.params_size += -(-x.nbytes // 128) * 128

  def chunks(self, op, name, tensors, repeat=1):
    """Weight chunks of layout.py from named tensors. repeat: the DSP reads them again for each band."""
    tensors = {f'{name}.{k}': v for k, v in tensors.items()}
    assert not set(tensors) & set(self.tensors)
    self.tensors.update(tensors)
    self.program.append((op, name))
    made = {'pieces': layout.pieces, 'narrow': lambda t: layout.narrow(t, SLOT),
            'matrix': lambda t: layout.matrix(t, SLOT, planes_param=False)[0]}[op](layout.fields(self.tensors, name))
    first = len(self.list)
    for c in made:
      assert op == 'pieces' or layout.size(c) <= SLOT
      self.list.append((self.size, layout.size(c)))
      self.size += layout.size(c)
    self.list += self.list[first:] * (repeat - 1)

  def matrix(self, name, L, order=None, repeat=1):
    """A matrix product. order: the input of each column. repeat: the DSP reads it again for each band."""
    if hasattr(L, 'hi'):  # two passes: the tiles of the high and the low bytes in turn
      t = {'weight_high': integral(n(L.hi), np.int8), 'weight_low': integral(n(L.lo), np.int8), 'exponent': integral(n(L.e), np.int32),
           'mantissa': integral(n(L.m), np.int32), 'bias': n(L.bh), 'bias_low': n(L.bl)}
      return self.chunks('pieces', name, t, repeat)
    q = n(L.q)
    k = q.shape[1] // 2 if L.wide else q.shape[1]
    if order is not None:
      q = np.concatenate([q[:, order]] + ([q[:, k + order]] if L.wide else []), 1)
    self.chunks('pieces', name, {'weight': integral(q, np.int8), 'exponent': integral(n(L.e), np.int32), 'mantissa': integral(n(L.m), np.int32),
                                 'bias': n(L.b)}, repeat)

  def depthwise(self, name, tensors):
    """A 7 x 7 depthwise filter: weight (channels, 7, 7), bias and shift of each channel. It is a parameter block."""
    tensors = {f'{name}.{k}': v for k, v in tensors.items()}
    assert not set(tensors) & set(self.tensors)
    self.tensors.update(tensors)
    self.program.append(('depthwise', name))
    self.params_size += -(-len(layout.depthwise_big(layout.fields(self.tensors, name))) // 128) * 128

  def norm(self, name, m):
    C = len(m.I)
    h = np.zeros(32, np.float32)
    h[:4], h[5] = (1 / C, float(m.eps), float(m.kg), float(m.km)), float(m.center)
    h = h.view(np.int32)
    h[4] = int(m.R)
    self.add(name, h, np.stack([halves(n(m.f)), halves(n(m.I))], 1))

  def gelu(self, name, g):
    """For each tile of 32 channels: shift, limit and size, then the vectors of the scales and of the codes for 0"""
    head = np.zeros((len(g.p) // 32, 32), np.int32)
    head[:, 0], head[:, 1], head[:, 2] = (n(x)[::32] for x in (g.shift, g.limit, g.size))
    self.add(name, np.concatenate([head.view(np.uint16), halves(n(g.scale)), halves(n(g.zero) + 32768)], 1))

  def metadata(self):
    print(f'{self.params_size / 1e6:.1f} MB parameters, {self.size / 1e6:.1f} MB weights, {sum(s for _, s in self.list) / 1e6:.1f} MB per frame in {len(self.list)} chunks')
    self.tensors['table'] = np.array(self.list + self.second, np.uint32)
    return {'format': layout.FORMAT, 'kind': 'big', 'magic': 0x31474942, 'slot': SLOT, 'offsets': self.offsets, 'second': len(self.second),
            'program': self.program}


def vision(f, L):
  f.add('gelu_tables', np.stack([lut_vector(r) for t in (sim.gelu_table(sim.gelu_tanh_h), L['stages.0.blocks.0.gelu'].table) for r in n(t)]))
  f.norm('stem.1', L['stem.1'])
  (a, b), _ = L['stem.x']
  f.add('stem.x', np.stack([halves(np.minimum(n(a), 32767)), halves(n(b))], 1))
  order = np.array([(2 * k + i // 4) * 16 + i % 4 * 4 + x for k in range(12) for i in (0, 4, 2, 6, 1, 5, 3, 7) for x in range(4)])
  f.matrix('stem.0', L['stem.0'], order, 16)

  def block(s, b):
    t = f'stages.{s}.blocks.{b}.'
    f.gelu(t + 'gelu', L[t + 'gelu'])
    f.norm(t + 'norm', L[t + 'norm'])
    d = L[t + 'conv_dw']
    f.depthwise(t + 'conv_dw', {'weight': integral(n(d.q), np.int16), 'bias': n(d.bias), 'shift': n(d.shift)})

  def weights(s, b, bands):
    first = len(f.list)
    [f.matrix(f'stages.{s}.blocks.{b}.mlp.{k}', L[f'stages.{s}.blocks.{b}.mlp.{k}']) for k in ('fc1', 'fc2')]
    f.list += f.list[first:] * (bands - 1)

  for s, b in BLOCKS:
    if b == 0 and s:
      C = 128 << s
      f.norm(f'stages.{s}.downsample.0', L[f'stages.{s}.downsample.0'])
      order = np.array([c * 4 + k for k in range(4) for c in range(C)])
      f.matrix(f'stages.{s}.downsample.1', L[f'stages.{s}.downsample.1'], order, 4 if s == 1 else 1)
    block(s, b)
    weights(s, b, (16, 4, 1, 1)[s])
  f.norm('head.norm', L['head.norm'])
  f.matrix('head.fc', L['head.fc'])


# ***** policy *****
def policy(f, P, w, narrow_weights):
  """P: layers of policy.py. w: weights in floating point. narrow_weights: layers of heads.py"""
  W = lambda k: w[k].double().cpu().numpy()

  def mlp(name):
    L = P[name]
    f.norm(name + '.norm', L.norm)
    f.gelu(name + '.gelu', L.gelu)
    f.matrix(name + '.fc', L.fc)
    f.matrix(name + '.proj', L.proj)

  offsets = []
  for side in ('off_policy', 'on_policy'):
    offsets.append(f.params_size)
    t = side + '.temporal_summarizer.'
    mlp(t + 'mlp1')
    mlp(t + 'mlp2')
    f.add(t + 'scale', halves(n(P[t + 'scale'])))
    f.add(t + 'position', n(P[t + 'pos']).reshape(9, 16, 2, 16, 32).transpose(0, 3, 1, 4, 2).astype(np.int16))  # frame, channel tile, site pair, channel, site
    for i in range(4):
      name = f'{t}transformer.layers.{i}.attention'
      a = P[name]
      f.norm(name + '.norm', a.norm)
      h = np.zeros(32, np.int32)
      h[:4] = a.e, a.m, a.b, a.shift
      f.add(name + '.header', h)
      for key, q in (('q_norm', a.qn), ('k_norm', a.kn)):
        h = np.zeros(32, np.float32)
        h[:2] = float(q.eps), float(q.kg)
        h = h.view(np.int32)
        h[2] = q.R
        f.add(f'{name}.{key}', h, halves(n(q.f)), halves(n(q.B)))
      k = len(f.list)
      f.matrix(name + '.attn', a.attn)
      parts = len(f.list) - k
      f.matrix(name + '.proj', a.proj)
      mlp(f'{t}transformer.layers.{i}.mlp')
      f.second += f.list[k:] if i < 3 else f.list[k + parts // 3 : k + parts]  # the last layer only needs the keys and values of old frames
  offsets.append(f.params_size)
  fl = lambda x: np.asarray(x, np.float32)
  T = P['off_policy.temporal_summarizer.transformer.layers.0.attention'].T
  f.add('attention_positions', np.repeat(n(T).astype(np.int16)[:, None], 64, 1))
  f.add('curves', fl(npu.curve(npu.gelu_tanh, 6.0)), fl(npu.curve(lambda u: u / (1 + np.exp(u)), 16.0)))
  z = torch.zeros(1, 1, 512)
  for side in ('off_policy', 'on_policy'):
    t = side + '.temporal_summarizer.'
    f.add(t + 'history_start', halves(n(P[t + 'mlp2'].run(P[t + 'mlp1'].run(z)))[0, 0]))
  steps = [n(P['feature_step']), *(n(P[s + '.temporal_summarizer.step']) for s in ('off_policy', 'on_policy'))]
  f.add('steps', *map(fl, steps))
  for side, st in zip(('off_policy', 'on_policy'), steps[1:]):
    t = side + '.temporal_summarizer.'
    f.add(t + 'inverse_step', fl(1 / st))
    [
      f.add(t + k, fl(W(f'{t}{k}.net.0.weight').T), fl(W(f'{t}{k}.net.0.bias')), fl(W(f'{t}{k}.net.2.weight').T))
      for k in ('desire_encoder', 'traffic_encoder', 'action_t_encoder')
    ]
  # output networks: single-precision layers, after all other weights. Their parameters are one block.
  params, later = [], []
  p, h = 'point_policy.', 'off_policy.temporal_hydra.'

  def add(*values):
    for v in values:
      v = np.asarray(v, np.float32).reshape(-1)
      params.append(np.pad(v, (0, -len(v) % 32)))

  def narrow(name, h):
    """8-bit weights: one pass of the matrix engine, two stores"""
    later.append(('narrow', name, {'weight': integral(h['q'].double().numpy(), np.int8), 'step': h['r'].double().numpy().astype(np.float32),
                                   'bias': h['bias'].double().numpy().astype(np.float32)}))

  def net(name):
    a, b = (narrow_weights[name + k] for k in ('.c_fc', '.c_proj'))
    add(W(name + '.norm.weight') / a['s'].double().numpy(), W(name + '.norm.bias') / a['s'].double().numpy(), 1 / b['s'].double().numpy())
    narrow(name + '.c_fc', a)
    narrow(name + '.c_proj', b)

  def last(names):
    """16-bit weights, as compile_npu.Stream.matrix"""
    name = names[0] if len(names) == 1 else names[0][:names[0].rindex('.') + 1] + '+'.join(k.rsplit('.', 1)[1] for k in names)
    S = npu.Stream()
    S.matrix(name, np.concatenate([W(k + '.weight') for k in names]), np.concatenate([W(k + '.bias') for k in names]))
    later.append(('matrix', name, layout.fields(S.tensors, name)))

  net(p + 'summarizer.mlp1')
  net(p + 'summarizer.mlp2')
  last([
    p + 'hydra.final_layer.' + k for k in ('lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'wide_from_device_euler', 'road_transform')
  ])
  net(p + 'hydra.head_mlp.pose')
  last([p + 'hydra.final_layer.pose'])
  add(W(p + 'hydra.scale_layer.pose.scale'))
  for k in ('plan', 'lead', 'lead_prob', 'desire_state'):
    net(f'{h}head_mlp.{k}')
    last([f'{h}final_layer.{k}'])
    if k in ('plan', 'lead'):
      add(W(f'{h}scale_layer.{k}.scale'))
  h = 'on_policy.temporal_hydra.'
  net(h + 'head_mlp.action')
  last([h + 'final_layer.action'])
  add(W(h + 'scale_layer.action.scale'))
  f.add('output_networks', np.concatenate(params))
  for op, name, tensors in later:
    f.chunks(op, name, tensors)
  return offsets


def main(source, folder):
  load = lambda name: torch.load(name, map_location='cpu', weights_only=False)
  V, P = load('vision.pt'), load('policy.pt')
  f = File()
  vision(f, V)
  if not torch.allclose(V['feature_step'], P['feature_step'], rtol=1e-6):
    raise ValueError('vision.pt and policy.pt do not belong together')
  f.offsets = policy(f, P, load('weights.pt'), load('heads.pt'))
  meta = f.metadata() | {'source_sha256': hashlib.sha256(Path(source).read_bytes()).hexdigest(), 'output_slices': SLICES}
  meta['dsp_sha256'] = hashlib.sha256(layout.big(f.tensors, meta)).hexdigest()
  npu.publish(Path(folder), 'big', f.tensors, meta)


if __name__ == '__main__':
  main(*sys.argv[1:])
