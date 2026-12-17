"""Weights of openpilot's big driving model with names: extract.py big_driving_tinygrad.pkl big_driving_supercombo.onnx weights.pt

openpilot ships this model only as a compiled tinygrad file. Its buffers have no names, but the kernel arguments follow the order of the ONNX graph.
The ONNX file is an older model with the same structure: SHA-256 09d080f36965..., from openpilot commit 6107da1cd.
"""

import io
import os
import pickle
import struct
import sys
from pathlib import Path

os.environ['DEV'] = 'CPU'
if tg := os.environ.get('TINYGRAD_PATH'):
  sys.path.insert(0, tg)
elif (tg_default := Path(__file__).resolve().parents[2] / 'openpilot' / 'tinygrad_repo').is_dir():
  sys.path.insert(0, str(tg_default))
import numpy as np
import onnx
import torch
from onnx import numpy_helper
from tinygrad.device import Buffer
from tinygrad.dtype import dtypes

TYPES = {'dtypes.half': np.float16, 'dtypes.f16': np.float16, 'dtypes.float': np.float32, 'dtypes.f32': np.float32, 'dtypes.bool': np.bool_}
P, OFF, ON = 'point_policy.hydra.final_layer.', 'off_policy.temporal_', 'on_policy.temporal_'
# The compiler moved these arguments.
MOVED = {
  3735: P + 'wide_from_device_euler.weight',
  3736: P + 'wide_from_device_euler.bias',
  3737: P + 'road_transform.weight',
  3738: P + 'road_transform.bias',
  3748: 'unsqueeze_3',
  3749: OFF + 'summarizer.spatial_pos_embedding.weight',
  3861: 'unsqueeze_7',
  3862: ON + 'summarizer.spatial_pos_embedding.weight',
  3833: OFF + 'hydra.scale_layer.plan.scale',
  3840: OFF + 'hydra.scale_layer.lead.scale',
}
CONSTANTS = ('scalar_tensor_default', 'val_548')


def arguments(path):
  """{slot: (type, values)} of the buffers that the compiled model keeps"""
  data, places, buffers = np.memmap(path, np.uint8, 'r'), {}, {}
  code = struct.unpack('<q', data[:8].tobytes())[0]

  def load(place):  # (size, offset) behind the pickled code
    if (place := tuple(place)) not in buffers:
      buffers[place] = Buffer('CPU', place[0], dtypes.uint8)
      places[id(buffers[place])] = place
    return buffers[place]

  unpickler = pickle.Unpickler(io.BytesIO(data[8 : 8 + code].tobytes()))
  unpickler.persistent_load = load
  found = {}
  for u in unpickler.load()['run'].captured._externs:
    if (place := places.get(id(u.arg.buffer))) is not None:
      raw = data[8 + code + place[1] :][: place[0]].tobytes()
      found[u.arg.slot] = (str(u.arg.dtype), np.frombuffer(raw, TYPES.get(str(u.arg.dtype), np.uint8)))
  return dict(sorted(found.items()))


def names(graph, weights):
  """Readable names for the weights of the ONNX graph, and the shapes of weights that are matrices"""
  matrices = [n for n in graph.node if n.op_type == 'MatMul' and n.input[1] in weights]
  found = {}
  for n in matrices:
    bias = next((b.input[1] for b in graph.node if b.op_type == 'Add' and b.input[0] == n.output[0] and b.input[1] in weights), None)
    found[n.input[1]] = bias and bias.removesuffix('.bias') + '.weight'
  without_bias = iter([
    f'{side}summarizer.{layer}.weight' for side in (OFF, ON) for layer in ('mlp1.c_fc', 'mlp1.c_proj', 'mlp2.c_fc', 'mlp2.c_proj', 'desire_encoder.net.2')
  ])
  matrix = {k: v or next(without_bias) for k, v in found.items()}
  blocks = [(s, b) for s, count in enumerate((3, 3, 27, 3)) for b in range(count)]
  gammas = [k for k in weights if k == 'view' or k.startswith('view_')]
  other = {k: f'vision.encoder.stages.{s}.blocks.{b}.gamma' for k, (s, b) in zip(gammas, blocks, strict=True)}
  return matrix, {**other, 'unsqueeze_3': OFF + 'summarizer.pos', 'unsqueeze_7': ON + 'summarizer.pos'}


def main(compiled, older, out):
  graph = onnx.load(older).graph
  initial = {i.name: numpy_helper.to_array(i) for i in graph.initializer}
  order = list(dict.fromkeys(x for n in graph.node for x in n.input if x in initial and initial[x].dtype.kind == 'f'))
  found = arguments(compiled)
  left = [v for slot, (dtype, v) in found.items() if slot not in MOVED and dtype not in ('dtypes.bool', 'dtypes.i64')]
  rest = [n for n in order if n not in MOVED.values() and n not in CONSTANTS]
  if [initial[n].size for n in rest] != [v.size for v in left]:
    raise ValueError('The compiled model has another structure')
  values = {**dict(zip(rest, left, strict=True)), **{n: found[slot][1] for slot, n in MOVED.items()}, **{n: initial[n] for n in CONSTANTS}}
  for mask in (v.reshape(288, 288) for dtype, v in found.values() if dtype == 'dtypes.bool'):
    if not np.array_equal(mask, np.tril(np.ones((288, 288), bool))):
      raise ValueError('The transformers have another mask')
  matrix, other = names(graph, order)
  weights = {}
  for n in order:
    v = values[n].reshape(initial[n].shape)
    weights[matrix.get(n) or other.get(n, n)] = torch.tensor(v.T.copy() if n in matrix else v.copy())  # matrices: (outputs, inputs)
  if bad := [k for k, v in weights.items() if k not in CONSTANTS and not torch.isfinite(v).all()]:
    raise ValueError(f'not finite: {bad}')
  torch.save(weights, out)
  print(len(weights), 'tensors', sum(v.numel() for v in weights.values()) / 1e6, 'M weights')


if __name__ == '__main__':
  main(*sys.argv[1:])
