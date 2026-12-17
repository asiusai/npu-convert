#!/usr/bin/env python3
"""Make the calibration file for monitoring.safetensors from driver camera images of many drives.
calibrate.py MODEL.onnx OUT.npz IMAGES...

export_images.py writes the monitoring-*.npy image files. Use at least 50 drives with day, night, and different roads.
"""
import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from tinygrad import Tensor
sys.path.insert(0, str(Path(__file__).parent))
import compile_npu as npu


class Trace:
  """Records the layers that compile_npu.py builds: {name: weights}, and the scale of the pixels."""
  def __init__(self, w):
    self.w, self.sources, self.pixels = w, {}, None
    self.step, self.mean = defaultdict(float), defaultdict(float)

  def raw(self, *_): pass
  def channel(self, *_): return 0.
  def smooth(self, _): return 0.
  def gelu(self, _): return 0., np.zeros(32), 0.

  def pointwise(self, name, source, step, zero, *_, **__):
    if self.pixels is None: self.pixels = (step, zero)
    self.sources[source] = name

  def depthwise(self, name, source, *_):
    self.sources[source] = name


class Graph:
  """The convolution layers of an ONNX model in execution order. The caller computes the layers: in floating point, or as the DSP does."""
  def __init__(self, path, names=None):
    """names: the weight names that compile_npu.py uses, when another exporter numbered them in a new way"""
    weights, self.nodes, self.structure, _ = npu.read_onnx(path)
    self.names = [n.removeprefix('model.') for n in weights] if names is None else names
    self.w, self.alias = npu.rename(weights, self.names), dict(zip(weights, map(str, self.names), strict=True))
    self.tensors = {k: Tensor(v) for k, v in self.w.items() if v.dtype == np.float32}
    self.trace = Trace(self.w)
    npu.monitoring_layers(self.trace)
    self.last = list(self.trace.sources.values())[-1]

  def walk(self, pixels, layer, gelu, scale, add, done=lambda name, x: None):
    """done sees each tensor that the DSP stores, in the order of its steps."""
    values, producer, ready = {}, {}, None
    for operation, inputs, outputs, attributes in self.nodes:
      source = self.alias.get(inputs[1], '').removesuffix('.weight') if operation == 'Conv' else ''
      if source in self.trace.sources:
        name = self.trace.sources[source]
        x = layer(name, source, values.get(inputs[0], pixels if not values else None), attributes)
      elif operation == 'Gelu' and inputs[0] in producer:
        name = producer[inputs[0]] + '.gelu'
        x = gelu(name, values[inputs[0]], attributes)
      elif operation == 'Mul' and any(i in producer for i in inputs):
        value, gain = sorted(inputs, key=lambda i: i not in producer)
        if gain not in self.alias: continue
        name, x = producer[value], scale(values[value], self.w[self.alias[gain]])
      elif operation == 'Add' and all(i in producer for i in inputs):
        # The newest tensor is the branch, and the other one the residual.
        residual, branch = sorted(inputs, key=lambda i: list(values).index(i))
        name, x = producer[branch], add(producer[branch], values[residual], values[branch])
      else: continue
      # A result waits for its scale and its residual. Then the DSP stores it.
      if ready is not None and ready[0] != name: done(*ready)
      ready = (name, x)
      values[outputs[0]], producer[outputs[0]] = x, name
      if name.removesuffix('.gelu') == self.last and (operation == 'Gelu' or not self.consumed_by_gelu(outputs[0])): break
    done(*ready)
    self.final = ready[0]
    return ready[1]

  def consumed_by_gelu(self, value):
    return any(operation == 'Gelu' and value in inputs for operation, inputs, _, _ in self.nodes)


# ***** floating point *****

def run_float(graph, pixels, done=lambda name, x: None, branch=lambda name, x: None):
  """branch sees the result of each layer before its residual."""
  w, (step, zero) = graph.tensors, graph.trace.pixels
  def layer(name, source, x, a):
    weight, bias = w[source + '.weight'], w[source + ('.bias' if source + '.bias' in w else '.weight_bias')]
    branch(name, y := x.conv2d(weight, bias, a['group'][0], a['strides'][0], padding=weight.shape[-1] // 2).realize())
    latest[0] = name
    return y
  def scale(x, gain):
    branch(latest[0], y := (x * Tensor(gain)).realize())
    return y
  def gelu(_, x, a):
    return (x.gelu() if a.get('approximate') == 'tanh' else x * 0.5 * (1 + (x / 2**0.5).erf())).realize()
  latest, x = [''], ((Tensor(pixels).float() * 256 - zero) * float(step[0])).realize()
  done('pixels', x)
  graph.walk(x, layer, gelu, scale, lambda _, residual, x: (residual + x).realize(), done)


def load(path, per=2):
  """The input images of the first layer, (n, planes, height, width) bytes. A windows file gives `per` images of each window: each camera 0.2 s ago and now."""
  if path.suffix != '.npz':
    return np.load(path, mmap_mode='r')
  with np.load(path) as data:
    p = data['planes']          # (windows, frames, cameras, 6, height, width)
  t = np.linspace(1, p.shape[1] - 1, per).astype(int)
  return np.stack([p[:, t - 1], p[:, t]], 3).reshape(-1, 24, *p.shape[-2:])


OUTLIER = 4      # times the 99th percentile of all files


def statistics(graph, files, batch=16):
  """Largest absolute value and mean per channel of every stored tensor.
  A scene can make a layer many times larger than all others: one empty road did that 180 times in the last block. Such a file does not count for
  that tensor, or its range would take the precision of all other scenes. The DSP limits the values there."""
  peaks, sums, dropped = {}, {}, set()
  def done(name, x):
    peak, mean = x.abs().max((0, 2, 3)).cat(x.mean((0, 2, 3))).numpy().reshape(2, -1)
    by_file, totals = peaks.setdefault(name, {}), sums.setdefault(name, {})
    by_file[path], totals[path] = np.maximum(by_file.get(path, 0), peak), totals.get(path, 0) + np.append(mean.astype(np.float64) * n, n)
  for path in files:
    images = load(path)
    for i in range(0, len(images), batch):
      n = len(x := np.array(images[i:i + batch]))
      run_float(graph, x, done)
  found = {}
  for name, by_file in peaks.items():
    largest = {path: peak.max() for path, peak in by_file.items()}
    kept = [path for path, value in largest.items() if value <= OUTLIER * np.percentile(list(largest.values()), 99)]
    dropped |= set(by_file) - set(kept)
    total = sum(sums[name][path] for path in kept)
    found['peak.' + name], found['mean.' + name] = np.max([by_file[path] for path in kept], 0), total[:-1] / total[-1]
  for path in sorted(dropped):
    print(f'{path.name} has values far above all other files: it does not set the ranges of those layers', flush=True)
  return found


# ***** the arithmetic of the DSP *****

def columns(x, size, stride, pad):
  """(n, channels, height, width) to (n, height, width, channels * size * size)"""
  if size == 1: return x.transpose(0, 2, 3, 1)
  x = np.pad(x - pad, ((0, 0), (0, 0), (1, 1), (1, 1))) + pad
  h, w = x.shape[2] - 2, x.shape[3] - 2
  parts = [x[:, :, i:i + h:stride, j:j + w:stride] for i in range(size) for j in range(size)]
  return np.stack(parts, 2).reshape(len(x), -1, *parts[0].shape[2:]).transpose(0, 2, 3, 1)


def store(total, bias, scale):
  """The output stage of the matrix engine. It keeps 8 guard bits, then applies the 10-bit mantissa."""
  e = np.floor(np.log2(scale * 512 * 1.0000001))
  mantissa = np.round(scale * 512 / 2.**e * 1024)
  return np.clip(np.floor(np.floor((total + bias) * 2.**(e + 7)) * mantissa / 2**18), 0, 65535)


def multiply(a, b):
  """vmpy(Vh,Vh):<<1:rnd:sat"""
  return np.clip((a * b * 2 + 0x8000) >> 16, -32768, 32767)


class Integer:
  """Runs the layers of compile_npu.Layers with the exact results of the DSP. All tensors are 16-bit codes."""
  def __init__(self, graph, layers, gelu):
    self.graph, self.layers, self.p = graph, layers, layers.integer
    c = npu.segments(gelu, npu.GELU_RANGE, npu.GELU_UNIT).reshape(3, 32, 2).astype(np.int64)
    e = np.arange(64)
    self.table = c[:, (e & 15) + 16 * (e >> 4 & 1), e >> 5]

  def layer(self, name, source, x, a, target=None):
    """target: the result in floating point. Its mean corrects the offset of the layer first."""
    p, stride = self.p[name], a['strides'][0]
    if 'q' in p:
      q, zero, size = p['q'][:, 0], np.broadcast_to(np.asarray(p['zero'], np.float64), x.shape[1])[None, :, None, None], p['q'].shape[-1]
      times, half = len(q) // x.shape[1], size // 2
      x = np.pad(x - zero, ((0, 0), (0, 0), (half, half), (half, half)))
      h, w = x.shape[2] - 2 * half, x.shape[3] - 2 * half
      total = sum(np.repeat(x[:, :, i:i + h:stride, j:j + w:stride], times, 1) * q[None, :, i, j, None, None] for i in range(size) for j in range(size))
      shift = 2.**p['shift'][None, :, None, None]
      run = lambda: np.clip(np.floor((total + p['bias'][None, :, None, None]) / shift), -32768, 32767) + 32768
      key, unit = 'bias', 1 / 2.**p['shift']
    else:
      size = p['high'].shape[-1]
      pad = np.broadcast_to(np.asarray(self.zeros if size > 1 else 0, np.float64), x.shape[1])[None, :, None, None]
      x = columns(x, size, stride, pad)
      upper, sums = np.floor(x / 256), {}
      for k in ('high', 'low'):
        w = p[k].reshape(len(p[k]), -1).T
        sums[k] = upper @ w + np.floor((x - 256 * upper) @ w / 256)        # the engine drops 8 bits of the low bytes
      def run():
        y = store(sums['high'], p['b_high'], p['multiplier'] * 256) + store(sums['low'], p['b_low'], p['multiplier'])
        return np.minimum(y, 65535).transpose(0, 3, 1, 2)
      key, unit = 'b_low', p['multiplier'] * 256
    y = run()
    if target is not None:
      error = (y - 32768 - target / self.layers.step[name][None, :, None, None]).mean((0, 2, 3))
      fix = np.round(error / unit)
      p[key] = p[key] - fix
      self.fix[name], y = fix.astype(np.int32), run()
    return y

  def gelu(self, name, x, _):
    p = {k: v[None, :, None, None].astype(np.int64) for k, v in self.p[name].items()}
    self.zeros = self.p[name]['zero']
    d = x.astype(np.int64) - 32768
    a = np.minimum(np.minimum(np.abs(d), 32767), p['limit']) << p['shift']
    u = a + multiply(a, p['gain'])
    f, c = (u & 511) << 6, self.table[:, u >> 9]
    h = c[0] + multiply(c[1] + multiply(c[2], f), f)
    return np.clip((np.maximum(d, 0) << 1) + p['zero'] - multiply(h, p['size']), 0, 65535).astype(np.float64)

  def run(self, pixels, done=lambda name, x: None, layer=None):
    self.zeros = self.graph.trace.pixels[1]
    return self.graph.walk(pixels.astype(np.float64) * 256, layer or self.layer, self.gelu, lambda x, _: x,
                           lambda name, residual, x: np.clip(residual + x - 32768, 0, 65535), done)

  def correct(self, pixels):
    """Remove the mean error of each layer in order, so that offsets do not grow through the network. Returns the corrections."""
    self.fix, wanted = {}, {}
    run_float(self.graph, pixels, branch=wanted.__setitem__)
    self.run(pixels, layer=lambda name, source, x, a: self.layer(name, source, x, a, wanted.pop(name).numpy().astype(np.float64)))
    return self.fix


def integer(graph, calibration):
  """The integer layers of a calibrated monitoring model"""
  _, layers = npu.monitoring(graph.w, calibration)
  return Integer(graph, layers, npu.gelu_tanh)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('onnx', type=Path)
  parser.add_argument('output', type=Path)
  parser.add_argument('images', nargs='+', type=Path)
  parser.add_argument('--new-structure', action='store_true', help='compile_npu.py and the DSP program already have the layers of the new model')
  args = parser.parse_args()
  old = dict(np.load(args.output)) if args.output.exists() else None
  structure = npu.read_onnx(args.onnx)[2]
  if old is not None and structure != str(old['structure']) and not args.new_structure:
    parser.exit(1, 'The model has a new structure. Change compile_npu.py and the DSP program first, then use --new-structure.\n')
  graph = Graph(args.onnx, old['names'] if old is not None and structure == str(old['structure']) else None)
  calibration = statistics(graph, args.images)
  # One image of each file for the corrections, at most 64
  images = np.stack([x[len(x) // 2] for x in map(load, args.images[::-(-len(args.images) // 64)]) if len(x)])
  calibration |= {'fix.' + k: v for k, v in integer(graph, calibration).correct(images).items()}
  source = hashlib.sha256(args.onnx.read_bytes()).hexdigest()
  np.savez_compressed(args.output, source=np.array(source), structure=np.array(structure), names=np.array(graph.names), **calibration)
  # How far is the integer network from floating point? The last layer is the most sensitive one.
  layers, wanted = integer(graph, calibration), {}
  run_float(graph, images, lambda name, x: wanted.update({'last': x.numpy()}))
  name, codes = graph.final, layers.run(images)
  step, zero = layers.layers.step[name.removesuffix('.gelu')], 32768
  if name.endswith('.gelu'): step, zero = step / 2, layers.p[name]['zero'][None, :, None, None]
  error = np.linalg.norm((codes - zero) * step[None, :, None, None] - wanted['last']) / np.linalg.norm(wanted['last'])
  print(f'{args.output}: {source[:16]}, {len(args.images)} files, error of the last convolution layer {100 * error:.2f} %')
