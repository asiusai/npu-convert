#!/usr/bin/env python3
"""Convert openpilot's driver monitoring ONNX model for the Hexagon DSP: compile_npu.py MODEL.onnx CALIBRATION.npz FOLDER

The weights become 16-bit integers in a safetensors file. tinygrad (extra/hexagon) packs them for the DSP program.
Also provides the GELU curves for big/export.py.
"""
import argparse
import base64
import hashlib
import pickle
from math import erfc, pi
from pathlib import Path

import numpy as np

import modelfile

FORMAT = '2'

# ***** ONNX *****

TYPES = {1: np.float32, 2: np.uint8, 6: np.int32, 7: np.int64, 9: np.bool_, 10: np.float16, 11: np.float64}


def fields(data):
  """(number, value) of each field in a protobuf message. A value is an integer or bytes."""
  at = 0

  def varint():
    nonlocal at
    value = shift = 0
    while True:
      byte = data[at]
      at += 1
      value |= (byte & 127) << shift
      shift += 7
      if byte < 128:
        return value

  while at < len(data):
    tag = varint()
    if tag & 7 == 0:
      yield tag >> 3, varint()
    else:
      size = {1: 8, 2: 0, 5: 4}[tag & 7] or varint()
      yield tag >> 3, data[at:at + size]
      at += size


def grouped(data):
  found: dict[int, list] = {}
  for number, value in fields(data):
    found.setdefault(number, []).append(value)
  return found


def packed(values):
  """Repeated integers: one field for each, or one packed field"""
  found = []
  for value in values:
    if isinstance(value, int):
      found.append(value)
      continue
    number = shift = 0
    for byte in value:
      number |= (byte & 127) << shift
      shift += 7
      if byte < 128:
        found.append(number)
        number = shift = 0
  return found


def tensor(data):
  f = grouped(data)
  dtype, shape = TYPES[f[2][0]], packed(f.get(1, []))
  if 9 in f:
    values = np.frombuffer(f[9][0], dtype)
  elif 7 in f:
    values = np.array(packed(f[7]), np.uint64).astype(np.int64)
  elif 5 in f:
    values = np.array(packed(f[5]), np.uint64).astype(np.int64).astype(dtype)
  elif 4 in f:
    values = np.frombuffer(b''.join(f[4]), np.float32)
  else:
    values = np.zeros(0, dtype)
  return bytes(f[8][0]).decode(), values.reshape(shape)


def attribute(data):
  """The name and the integers or the text of a node attribute"""
  f = grouped(data)
  return bytes(f[1][0]).decode(), packed(f.get(8, f.get(3, []))) or b''.join(f.get(4, [])).decode(errors='replace')


def read_onnx(path):
  """Weights in the order of their first use, the nodes (operation, inputs, outputs, attributes), a hash of the structure, and the metadata.
  The structure has all operations, connections, shapes and small constants, but no names and no weight values."""
  model = grouped(memoryview(path.read_bytes()))
  graph = grouped(model[7][0])
  stored = dict(tensor(t) for t in graph[5])
  known = {bytes(grouped(v)[1][0]).decode(): f'input {i}' for i, v in enumerate(graph[11])}
  weights, nodes, structure = {}, [], hashlib.sha256()
  for i, node in enumerate(map(grouped, graph[1])):
    operation, inputs, outputs = bytes(node[4][0]).decode(), *([bytes(x).decode() for x in node.get(k, [])] for k in (1, 2))
    nodes.append((operation, inputs, outputs, dict(map(attribute, node.get(5, [])))))
    line = [operation, *sorted(bytes(a).hex() for a in node.get(5, []))]
    for name in inputs:
      if name in stored and name not in weights:
        x = weights[name] = stored[name]
        known[name] = f'weight {len(weights)}'
        line.append(f'{x.dtype} {x.shape} {x.tolist() if x.dtype.kind != "f" or x.size == 1 else ""}')
      line.append(known[name] if name else '')
    known |= {name: f'node {i}.{k}' for k, name in enumerate(outputs)}
    structure.update('\n'.join([*line, '']).encode())
  metadata = {bytes(f[1][0]).decode(): bytes(f[2][0]).decode() for f in map(grouped, model.get(14, []))}
  return weights, nodes, structure.hexdigest(), metadata


# ***** tables *****

GELU_RANGE, GELU_UNIT = 6.0, 0.17 / 32000
SEGMENT = np.linspace(0, 1, 65)
BASIS = np.stack([np.ones(65), SEGMENT, SEGMENT * SEGMENT], 1)


def gelu_erf(u):
  return u * 0.5 * np.vectorize(erfc)(u / 2**0.5)


def gelu_tanh(u):
  return u * 0.5 * (1 - np.tanh((2 / pi)**0.5 * (u + 0.044715 * u**3)))


def lut_vector(values):
  """64 halfwords in vlut16 order: entry e is in word (e & 15) + 16 * (e >> 4 & 1), half e >> 5."""
  v, e = np.zeros((32, 2), np.int16), np.arange(64)
  v[(e & 15) + 16 * (e >> 4 & 1), e >> 5] = values
  return v.reshape(-1)


def segment_values(h, limit, unit):
  """Base, slope and curve of h(u) on 64 segments: (3, 64) integers"""
  c = np.stack([np.linalg.lstsq(BASIS, h((s + SEGMENT) * limit / 64) / unit, rcond=None)[0] for s in range(64)], 1)
  return np.round(c).astype(np.int64)


def segments(h, limit, unit):
  """The segments in vlut16 order"""
  return np.concatenate([lut_vector(r) for r in segment_values(h, limit, unit)])


def curve_values(h, limit):
  """The curve of a floating-point layer: the segments (3, 64), the range and the unit"""
  unit = np.abs(h(np.linspace(0, limit, 4097))).max() / 32000
  return segment_values(h, limit, unit), limit, unit


def curve(h, limit):
  """The table for floating-point layers: the segments, then the range and the unit"""
  unit = np.abs(h(np.linspace(0, limit, 4097))).max() / 32000
  last = np.zeros(32, np.float32)
  last[:2] = limit, unit
  return np.concatenate([segments(h, limit, unit).view(np.float32), last])


def curves():
  return np.concatenate([curve(gelu_erf, 6.0), curve(gelu_tanh, 6.0), curve(lambda u: u / (1 + np.exp(u)), 16.0), curve(lambda u: 1 / (1 + np.exp(u)), 16.0)])


# ***** integer layers *****

def halves(values):
  """Channel parameters as halfword vectors: 32 channels, each for two sites"""
  return np.repeat(np.asarray(values).reshape(-1, 32), 2, 1).astype(np.int64).astype(np.uint16)


def depthwise_order(channels, outputs):
  """Two outputs per channel: output tile 2c+m holds the outputs m of the input channels of tile c."""
  times = outputs // channels
  return np.arange(outputs) if times == 1 else np.arange(outputs).reshape(-1, 32, times).transpose(0, 2, 1).reshape(-1)


LOW_CENTER, LOW_CODES = 2**27, 8192      # the low bytes of the weights add a correction around this sum, but at most at this output code


def hmx_scale(value):
  """Round a positive multiplier up to 2^e * (1 + m/1024), which the matrix engine applies exactly."""
  e = np.floor(np.log2(value))
  return 2.**e * (1 + np.ceil((value / 2.**e - 1) * 1024 - 1e-9) / 1024)


class Layers:
  """Convolution layers with 16-bit activations and weights. Activation code = value / step + 32768, or + zero after gelu.
  Each method adds its parameters to the output in execution order."""
  def __init__(self, weights, calibration, gelu, margin, floor):
    """floor(name): a channel keeps at least 1/floor of the largest range in its layer. Quiet channels can wake up on other roads."""
    def load(prefix):
      return {k.removeprefix(prefix): v.astype(np.float64) for k, v in calibration.items() if k.startswith(prefix)}
    self.w, self.mean, self.fix, self.margin = weights, load('mean.'), load('fix.'), margin
    self.peak = {k: np.maximum(v, v.max() / floor(k)) for k, v in load('peak.').items()}
    self.step: dict[str, np.ndarray] = {}
    self.zero: dict[str, np.ndarray] = {}
    self.integer: dict[str, dict] = {}         # the parameters of each layer, for calibrate.py
    self.tensors: dict[str, np.ndarray] = {}   # the named tensors of the model file, and the layers that use them
    self.program: list[tuple[str, str]] = []
    self.raw('gelu_table', segments(gelu, GELU_RANGE, GELU_UNIT))

  def raw(self, name, value):
    """A block that the DSP reads as it is"""
    self.tensors[name] = value
    self.program.append(('raw', name))

  def record(self, kind, name, **tensors):
    self.tensors.update({f'{name}.{k}': v for k, v in tensors.items()})
    self.program.append((kind, name))

  def channel(self, *names):
    return np.maximum(np.max([self.peak[n] for n in names], 0), 1e-3) * self.margin / 32767

  def smooth(self, name):
    """Before gelu: leave room for its negative lobe."""
    return np.maximum(self.peak[name], 1.0) * self.margin / 32767

  def weights(self, name):
    return self.w[name + '.weight'].astype(np.float64), self.w[name + ('.bias' if name + '.bias' in self.w else '.weight_bias')].astype(np.float64)

  def pointwise(self, name, source, step_in, zero_in, step_out, mean, gain=None, order=None):
    """order: the input of each weight column, or -1 for an unused column"""
    w, bias = self.weights(source)
    if gain is not None:
      w, bias = w * gain[:, None, None, None], bias * gain
    k = w * step_in[None, :, None, None]                                                        # value per input code
    multiplier = hmx_scale(np.maximum(np.abs(k).max((1, 2, 3)) / 32639 / step_out, 2.**-24))    # output codes per weight code
    unit = (multiplier * step_out)[:, None, None, None]
    q = np.round(k / unit)
    low = (q + 128) % 256 - 128
    high = (q - low) / 256
    # Weight rounding moves the mean output. Correct it with the calibrated mean input.
    bias = bias - ((q * unit - k) * (mean / step_in)[None, :, None, None]).sum((1, 2, 3))
    zeros = np.broadcast_to(np.asarray(zero_in, np.float64), q.shape[1])[None, :, None, None]
    offset = bias / step_out - (q * zeros).sum((1, 2, 3)) * multiplier + 32768 + 1.0
    # The matrix engine cannot store negative results. The low pass is a correction around LOW_CENTER, which the high pass gives up.
    high_offset = offset + (low * zeros).sum((1, 2, 3)) * multiplier - np.minimum(LOW_CENTER * multiplier, LOW_CODES)
    b_high = np.round(high_offset / multiplier / 65536)
    b_low = np.round((offset - b_high * multiplier * 65536) / multiplier / 256) - self.fix.get(name, 0)
    self.step[name] = step_out
    self.integer[name] = dict(high=high, low=low, b_high=b_high, b_low=b_low, multiplier=multiplier)

    if np.abs(q).max() > 32767:
      raise ValueError(f'The weights of layer {name} do not fit in 16 bits')
    extra = {} if order is None else {'order': np.asarray(order, np.int32)}
    self.record('pointwise', name, weight=q.astype(np.int16), multiplier=multiplier.astype(np.float64),
                offset_high=b_high.astype(np.int64).astype(np.int32), offset_low=b_low.astype(np.int64).astype(np.int32), **extra)

  def depthwise(self, name, source, step_in, zero_in, step_out, mean):
    """Returns the order of the output channels."""
    w, bias = self.weights(source)
    channels = len(step_in)
    times = len(w) // channels
    k = w * np.repeat(step_in, times)[:, None, None, None] / step_out[:, None, None, None]      # output codes per input code
    # Each channel has its own shift. The products of 16-bit codes must fit in 32 bits.
    peak, total = np.maximum(np.abs(k).max((1, 2, 3)), 1e-9), np.maximum(np.abs(k).sum((1, 2, 3)), 1e-9)
    shift = np.minimum(np.floor(np.log2(np.minimum(32767 / peak, 65000 / total))), 24)
    scale = 2.**shift
    q = np.round(k * scale[:, None, None, None])
    bias = bias - (q / scale[:, None, None, None] - k).sum((1, 2, 3)) * np.repeat(mean / step_in, times) * step_out
    bias = np.round((bias / step_out + 0.5) * scale) - self.fix.get(name, 0)
    self.step[name] = step_out
    self.integer[name] = dict(q=q, bias=bias, shift=shift, zero=zero_in)

    self.record('depthwise', name, weight=q[:, 0].astype(np.int16), bias=bias.astype(np.float64), shift=shift.astype(np.int32),
                zero=np.broadcast_to(np.asarray(zero_in, np.float64), channels).copy())
    return depthwise_order(channels, len(q))

  def gelu(self, name):
    """gelu(x) = max(x, 0) - h(|x|). The output step is half of the input step. The zero code leaves room for the negative lobe."""
    step = self.step[name] / 2
    self.zero[name] = np.ceil(0.1701 / step) + 2
    ratio = self.step[name] * 32768 / GELU_RANGE                        # table code per input code
    shift = np.clip(np.floor(np.log2(ratio)), 0, 14)
    gain = np.minimum(np.round((ratio / 2.**shift - 1) * 32768), 32767)  # the table code is a + a * gain
    limit = np.minimum(np.floor(32766 / ratio), 32767)
    values = (limit, shift, gain, np.round(GELU_UNIT / step * 32768), self.zero[name])
    self.integer[name + '.gelu'] = dict(zip(('limit', 'shift', 'gain', 'size', 'zero'), values, strict=True))
    self.record('gelu', name + '_gelu', **{k: np.asarray(v).astype(np.int64) for k, v in zip(('limit', 'shift', 'gain', 'size', 'zero'), values, strict=True)})
    return step, self.zero[name], self.mean[name + '.gelu']



# ***** floating-point layers *****


class Stream:
  """Weight matrices in the order in which the DSP uses them, and the other parameters, as named tensors"""
  def __init__(self):
    self.tensors: dict[str, np.ndarray] = {}
    self.program: list[tuple[str, str]] = []

  def matrix(self, name, w, bias=None, q8=None):
    """w: (outputs, inputs). q8: (weights, step of each row) with 8 bits, from quantize_policy.py. Otherwise the weights get 16 bits.
    The DSP reads the number of weight planes from the parameters."""
    n, k = w.shape
    w = np.pad(w.astype(np.float64), ((0, -n % 32), (0, -k % 64)))
    bias = np.zeros(len(w), np.float32) if bias is None else np.pad(bias.astype(np.float32), (0, -n % 32))
    if q8 is None:
      step = np.maximum(np.abs(w).max(1), 1e-12) / 32639
      q = np.round(w / step[:, None]).astype(np.int16)
    else:
      # One pass of the matrix engine: the 8-bit weights take the place of the high bytes.
      q = np.pad(q8[0].astype(np.int64), ((0, -n % 32), (0, -k % 64))).astype(np.int8)
      step = np.pad(q8[1].astype(np.float64), (0, -n % 32), constant_values=1.0)
    self.tensors.update({f'{name}.weight': q, f'{name}.step': step.astype(np.float32), f'{name}.bias': bias.astype(np.float32)})
    self.program.append(('matrix', name))

  def add(self, name, *values):
    self.tensors.update({f'{name}.{i}': np.asarray(v, np.float32).reshape(-1) for i, v in enumerate(values)})
    self.program.append(('add', name))


def pack(kind, layers, stream, extra=()):
  """The named tensors and the metadata of a model file"""
  tensors = {**layers.tensors, **stream.tensors, 'curves': curves(), **dict(extra)}
  groups = [name for kind_, name in layers.program + stream.program if kind_ != 'raw']
  for name in groups:          # a name must not be the start of another one
    if any(other != name and other.startswith(name + '.') for other in groups):
      raise ValueError(f'The tensors of {name} would include the tensors of another layer')
  meta = {'format': FORMAT, 'kind': kind}
  return tensors, meta


# ***** driver monitoring model *****

def patch_order():
  """The first layer sees 12 x 12 pixels every 8 pixels. Columns: 2 groups of 8 pixels (the last 4 unused) x 12 rows x 8 pixels."""
  order = np.full(192, -1)
  for row in range(12):
    for col in range(12):
      order[col // 8 * 96 + row * 8 + col % 8] = (row % 4 * 4 + col % 4) * 9 + row // 4 * 3 + col // 4
  return order


def monitoring_layers(layers):
  w, n, mean = layers.w, '_vision._backbone.', layers.mean
  s, z, m = np.full(16, 1 / 255 / 256), 0, mean['pixels']          # a pixel is code pixel * 256, and zero is code 0
  for name, source in (('a0', 'conv_stem'), ('a1', 'blocks.0.0.conv'), ('a2', 'blocks.0.1.conv'), ('a3', 'blocks.1.0.conv'), ('a4', 'blocks.1.1.conv')):
    order, shape = None, w[f'{n}{source}.weight'].shape
    if name == 'a0':
      order = patch_order()
    elif shape[-1] == 3:
      layers.raw(name + '_input_zero', halves(z))
      order = (np.arange(shape[1])[None] * 9 + np.arange(9)[:, None]).reshape(-1)      # the position in the filter first, then the channel
    layers.pointwise(name, n + source, s, z, layers.smooth(name), m, order=order)
    s, z, m = layers.gelu(name)
  for stage in (2, 3):
    out = layers.channel(*[f's{stage}.b{b}.out' for b in range(6)])    # all blocks of a stage add to the same tensor
    for b in range(6):
      t, source = f's{stage}.b{b}.', f'{n}blocks.{stage}.{b}.'
      if source + 'dw_start.conv.weight' in w:
        layers.depthwise(t + 'start', source + 'dw_start.conv', s, z, layers.channel(t + 'start'), m)
        s, z, m = layers.step[t + 'start'], 32768, mean[t + 'start']
      layers.pointwise(t + 'exp', source + 'pw_exp.conv', s, z, layers.smooth(t + 'exp'), m)
      s, z, m = layers.gelu(t + 'exp')
      if source + 'dw_mid.conv.weight' in w:
        layers.depthwise(t + 'mid', source + 'dw_mid.conv', s, z, layers.smooth(t + 'mid'), m)
        s, z, m = layers.gelu(t + 'mid')
      layers.pointwise(t + 'out', source + 'pw_proj.conv', s, z, out, m)
      s, z, m = out, 32768, mean[t + 'out']
  layers.pointwise('last', n + 'blocks.4.0.conv', s, z, layers.smooth('last'), m)
  layers.gelu('last')


def monitoring(w, calibration):
  layers, n = Layers(w, calibration, gelu_tanh, 1.5, lambda name: 32), '_vision._backbone.'
  monitoring_layers(layers)
  # Two layers, then the small output networks side by side as four layers
  stream = Stream()
  stream.add('head.inputs', layers.step['last'] / 2 / 96, layers.zero['last'], np.concatenate([w['unsqueeze'].reshape(-1), w['rsqrt'].reshape(-1)]))
  stream.matrix(n + 'conv_head', w[n + 'conv_head.weight'][:, :, 0, 0], w[n + 'conv_head.weight_bias'])
  stream.matrix(n + 'classifier', w[n + 'classifier.weight'], w[n + 'classifier.bias'])
  heads = ('pose', 'faceprob', 'eyeprob', 'eyeclosed', 'phone', 'sleep')
  names = [f'_driver_predictor_{side}.heads.{h}' for side in ('lhd', 'rhd') for h in heads] + ['_summary_predictor']
  for i, layer in enumerate(('0.1', '1.0', '2.0', '3')):
    blocks = [(w[f'{x}.{layer}.weight'], w[f'{x}.{layer}.bias']) for x in names]
    full, row, col = np.zeros((sum(len(b) for _, b in blocks), sum(a.shape[1] for a, _ in blocks) if i else 515), np.float32), 0, 0
    for a, b in blocks:
      full[row:row + len(b), col:col + a.shape[1]] = a
      row, col = row + len(b), col + a.shape[1] if i else 0
    stream.matrix(f'heads.{layer}', full, np.concatenate([b for _, b in blocks]))
  return pack('monitoring', layers, stream), layers


def rename(weights, names):
  return {str(n): x.astype(np.float32) if x.dtype == np.float16 else x for n, x in zip(names, weights.values(), strict=True)}


def convert(source, calibration):
  """Returns the named tensors of monitoring.safetensors and its metadata."""
  source_sha256 = hashlib.sha256(source.read_bytes()).hexdigest()
  if source_sha256 != str(calibration['source']):
    raise ValueError(f'Calibration does not match {source.name} ({source_sha256[:16]}). Re-run calibrate.py.')
  weights, _, _, metadata = read_onnx(source)
  (tensors, meta), _ = monitoring(rename(weights, calibration['names']), calibration)
  slices = pickle.loads(base64.b64decode(metadata['output_slices']))
  meta |= {'source_sha256': source_sha256, 'output_slices': {k: [v.start, v.stop] for k, v in slices.items()}}
  return tensors, meta


def publish(folder, name, tensors, meta):
  """Write a model file to openpilot/selfdrive/npu/models"""
  path = Path(folder) / f'{name}.safetensors'
  modelfile.write(path, tensors, meta)
  print(f'{path}: {path.stat().st_size / 1e6:.1f} MB')


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  for argument in ('onnx', 'calibration', 'folder'):
    parser.add_argument(argument, type=Path)
  args = parser.parse_args()
  with np.load(args.calibration) as data:
    try:
      tensors, meta = convert(args.onnx, dict(data))
    except ValueError as error:
      parser.exit(1, f'{error}\n')
  publish(args.folder, 'monitoring', tensors, meta)
