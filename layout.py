"""The model files of the NPU: safetensors files with named integer tensors, and the memory layout that the DSP programs read.

The weights of the matrices and of the convolutions are in their natural order: (outputs, inputs) and (channels, rows, columns).
build() puts them into the tiles of the matrix engine, with the per-row words, in the order of the DSP program (metadata 'program').
Small parameter blocks (norms, tables, encoders) are stored as the DSP reads them. Needs only NumPy.
"""
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np

FORMAT = '1'
DTYPES = {'I8': np.int8, 'U8': np.uint8, 'I16': np.int16, 'U16': np.uint16, 'I32': np.int32, 'U32': np.uint32, 'I64': np.int64,
          'F32': np.float32, 'F64': np.float64}
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}


# ***** safetensors *****

def read(path):
  """(tensors, metadata) of a safetensors file. The tensors are read-only views of the mapped file."""
  with open(path, 'rb') as f:
    data = mmap.mmap(f.fileno(), 0, prot=mmap.PROT_READ)
  size = int.from_bytes(data[:8], 'little')
  header = json.loads(data[8:8 + size])
  metadata = {k: json.loads(v) for k, v in header.pop('__metadata__', {}).items()}
  tensors = {}
  for name, t in header.items():
    start, end = t['data_offsets']
    tensors[name] = np.frombuffer(data, DTYPES[t['dtype']], (end - start) // np.dtype(DTYPES[t['dtype']]).itemsize, 8 + size + start).reshape(t['shape'])
  return tensors, metadata


def metadata(path):
  """The metadata of a safetensors file, without its tensors"""
  with open(path, 'rb') as f:
    header = json.loads(f.read(int.from_bytes(f.read(8), 'little')))
  return {k: json.loads(v) for k, v in header.get('__metadata__', {}).items()}


def write(path, tensors, metadata):
  """Write a safetensors file. The metadata values are stored as JSON strings."""
  header, offset, parts = {}, 0, []
  for name, t in tensors.items():
    t = np.ascontiguousarray(t)
    header[name] = {'dtype': NAMES[t.dtype], 'shape': list(t.shape), 'data_offsets': [offset, offset + t.nbytes]}
    parts.append(t.tobytes())
    offset += t.nbytes
  header['__metadata__'] = {k: json.dumps(v, separators=(',', ':')) for k, v in metadata.items()}
  text = json.dumps(header, separators=(',', ':')).encode()
  text += b' ' * (-len(text) % 8)
  Path(path).write_bytes(len(text).to_bytes(8, 'little') + text + b''.join(parts))


# ***** tiles and words *****

def weight_tiles(w):
  """(outputs, inputs) bytes to tiles: byte k/4*128 + c*4 + k%4 for input k and output c"""
  out, inputs = w.shape
  words = np.ascontiguousarray(w, np.int8).view(np.int32)          # the 4 bytes k%4 stay together: move them as one word
  return words.reshape(out // 32, 32, inputs // 32, 8).transpose(0, 2, 3, 1).reshape(out // 32, inputs // 32, 256).view(np.int8)


def halves(values):
  """Channel parameters as halfword vectors: 32 channels, each for two sites"""
  return np.repeat(np.asarray(values).reshape(-1, 32), 2, 1).astype(np.int64).astype(np.uint16)


def scale_word(value):
  """out = floor(sum * 2^(e-15) * (1 + m/1024) / 512)"""
  value = value * 512
  e = np.floor(np.log2(value))
  m = np.round((value / 2**e - 1) * 1024)
  e, m = np.where(m == 1024, e + 1, e), np.where(m == 1024, 0, m)
  if not np.all((m >= 0) & (e + 15 >= 0) & (e + 15 < 32)):
    raise ValueError('A layer has a scale that the DSP cannot apply')
  return ((e + 15).astype(np.uint32) << 10) | m.astype(np.uint32)


def split(q):
  """16-bit weights as two passes of bytes: q = 256 high + low"""
  low = (q + 128) % 256 - 128
  return (q - low) // 256, low


def size(chunk):
  """Bytes of a chunk: a tuple of contiguous arrays and bytes"""
  return sum(p.nbytes if isinstance(p, np.ndarray) else len(p) for p in chunk)


def assemble(parts):
  """One buffer from bytes and contiguous arrays, with one copy of each"""
  out, at = np.empty(size(parts), np.uint8), 0
  for p in parts:
    data = p.reshape(-1).view(np.uint8) if isinstance(p, np.ndarray) else np.frombuffer(p, np.uint8)
    out[at:at + len(data)] = data
    at += len(data)
  return memoryview(out)


# ***** the layers of the small models: 16-bit integer convolutions *****

def pointwise(t):
  """weight (outputs, inputs, rows, columns) int16, multiplier (output codes per weight code), offset_high and offset_low int32,
  order (optional): the input of each weight column, or -1 for an unused column"""
  planes = []
  for x in split(t['weight'].astype(np.int64)):
    x = x.reshape(len(x), -1)
    if 'order' in t:
      x = np.where(t['order'] >= 0, x[:, t['order']], 0)
    planes.append(weight_tiles(np.pad(x, ((0, 0), (0, -x.shape[1] % 64)))))                   # each plane starts at a 2 KB boundary
  m = t['multiplier']
  words = [scale_word(m * 256), t['offset_high'].astype(np.uint32), scale_word(m), t['offset_low'].astype(np.uint32)]
  return np.stack(words).reshape(4, -1, 32).transpose(1, 0, 2).astype(np.uint32).tobytes() + np.stack(planes, 1).tobytes()


def depthwise_order(channels, outputs):
  """Two outputs per channel: output tile 2c+m holds the outputs m of the input channels of tile c."""
  times = outputs // channels
  return np.arange(outputs) if times == 1 else np.arange(outputs).reshape(-1, 32, times).transpose(0, 2, 1).reshape(-1)


def depthwise(t):
  """weight (outputs, rows, columns) int16, bias float64 (codes before the zero correction), shift int32, zero (code of 0 of each input channel)"""
  q, zero_in = t['weight'], t['zero']
  times, size = len(q) // len(zero_in), q.shape[-1]
  order = depthwise_order(len(zero_in), len(q))
  q = q[order].astype(np.int64)
  zero = np.repeat(zero_in - 32768, times)[order]
  bias = t['bias'][order] - q.sum((1, 2)) * zero
  if np.abs(bias).max() >= 2**31:
    raise ValueError('The offset of a depthwise layer does not fit in 32 bits')
  head = np.stack([bias.reshape(-1, 32).astype(np.int32), t['shift'][order].reshape(-1, 32).astype(np.int32), halves(zero).view(np.int32)], 1)
  # Halfword pairs for an even and for an odd site. The filter of an even site starts at an even site only with an even number of columns on the left.
  side = (1, 0) if size // 2 % 2 else (0, 1)
  pairs = [np.pad(q, ((0, 0), (0, 0), s)).reshape(-1, 32, size, (size + 1) // 2, 2).transpose(0, 2, 3, 1, 4) for s in (side, side[::-1])]
  return head.tobytes() + np.stack(pairs, 2).astype(np.int16).tobytes()


def gelu(t):
  """limit, shift, gain, size and zero of each channel"""
  return np.stack([halves(t[k]) for k in ('limit', 'shift', 'gain', 'size', 'zero')], 1).tobytes()


# ***** matrices of the floating-point layers *****

def matrix(t, slot, planes_param=True):
  """weight (outputs, inputs) int16 for two passes or int8 for one, step float32 (value of a weight unit of each row), bias float32.
  Rows and columns are padded to 32 and 64. Returns the chunks of at most one memory slot, and the parameter with the number of passes."""
  q = t['weight'].astype(np.int64)
  nt, kt = q.shape[0] // 32, q.shape[1] // 32
  if t['weight'].dtype == np.int16:
    high, low = split(q)
    scale, planes = t['step'] * np.float32(256), [weight_tiles(high), weight_tiles(low)]
  else:
    high, low, scale, planes = q, np.zeros_like(q), t['step'], [weight_tiles(q)]

  def words(e, b):
    return np.stack([np.full(len(q), e << 10, np.int64), b], 1).reshape(nt, 32, 2).transpose(0, 2, 1)
  sets = [words(7, -128 * high.sum(1) + (1 << 24)), words(16, -128 * high.sum(1)), words(11, -128 * low.sum(1) + (1 << 20))]
  tail = np.concatenate([np.concatenate(sets, 1).astype(np.int32).reshape(nt, -1).view(np.float32), scale.astype(np.float32).reshape(nt, 32),
                         t['bias'].astype(np.float32).reshape(nt, 32)], 1)
  tiles = np.stack(planes, 1).reshape(nt, -1)
  per = slot // (kt * 1024 * len(planes) + 1024)
  chunks = [(tiles[i:i + per], tail[i:i + per]) for i in range(0, nt, per)]
  return chunks, ([np.float32(len(planes))] if planes_param else [])


def narrow(t, slot):
  """The 8-bit output networks of the big model: weight (outputs, inputs) int8, step, bias. One pass, two stores."""
  q = t['weight'].astype(np.int64)
  nt, kt = q.shape[0] // 32, q.shape[1] // 32
  def words(e, b):
    return np.stack([np.full(len(q), e << 10, np.int64), b.astype(np.int64)], 1).reshape(nt, 32, 2).transpose(0, 2, 1)
  sets = [words(7, -128 * q.sum(1) + (1 << 24)), words(16, -128 * q.sum(1)), words(0, 0 * t['step'])]
  tail = np.concatenate([np.concatenate(sets, 1).astype(np.int32).reshape(nt, -1).view(np.float32), t['step'].astype(np.float32).reshape(nt, 32),
                         t['bias'].astype(np.float32).reshape(nt, 32)], 1)
  planes = weight_tiles(q).reshape(nt, -1)
  per = slot // (kt * 1024 + 1024)
  return [(planes[i:i + per], tail[i:i + per]) for i in range(0, nt, per)]


def pieces(t):
  """The matrices of the big vision network and transformers: weight (outputs, inputs) int8, exponent, mantissa and bias of each row.
  Two passes (weight_high and weight_low): the tiles of the high and the low bytes take turns, the low pass with exponent - 8 and its own bias."""
  if 'weight_low' in t:
    hi, lo, columns = t['weight_high'], t['weight_low'], t['weight_high'].shape[1]
    q = np.stack([hi.reshape(-1, 32, columns), lo.reshape(-1, 32, columns)], 1).reshape(-1, columns)
    def turn(a, b):
      return np.stack([np.asarray(a).reshape(-1, 32), np.asarray(b).reshape(-1, 32)], 1).reshape(-1)
    e, m, b = turn(t['exponent'], t['exponent'] - 8), turn(t['mantissa'], t['mantissa']), turn(t['bias'], t['bias_low'])
  else:
    q, e, m, b = t['weight'], t['exponent'], t['mantissa'], t['bias']
  offset = b - 128 * q.sum(1, dtype=np.int64)
  assert np.abs(offset).max() < 2**31 and e.min() >= 0 and e.max() < 32
  words = np.stack([(e.astype(np.int64) << 10 | m.astype(np.int64)), offset.astype(np.int64)])
  words = words.reshape(2, -1, 32).transpose(1, 0, 2).astype(np.int32)
  w = weight_tiles(q)
  tiles = w.shape[1]
  if tiles % 2:
    w = np.pad(w, ((0, 0), (0, 1), (0, 0)))
  segments = -(-tiles // 64)
  if segments == 1:
    per = 64 // w.shape[1]
    return [(w[i:i + per], words[i:i + per]) for i in range(0, len(w), per)]
  return [(w[i, 64 * s:64 * s + 64], *([words[i]] if s == 0 else [])) for i in range(len(w)) for s in range(segments)]


def depthwise_big(t):
  """The 7 x 7 depthwise filters of the big vision network: weight (channels, 7, 7) int16, bias and shift of each channel"""
  q = np.pad(t['weight'], ((0, 0), (0, 0), (1, 0))).reshape(-1, 32, 28, 2).transpose(0, 2, 1, 3).astype(np.int16)  # channel tile, 7 x 4 pairs, channel, 2
  return np.concatenate([q.reshape(len(q), -1).view(np.int32), t['bias'].reshape(-1, 32).astype(np.int64).astype(np.int32),
                         t['shift'].reshape(-1, 32).astype(np.int32)], 1).tobytes()


# ***** model files *****

def fields(tensors, name):
  prefix = name + '.'
  return {k.removeprefix(prefix): v for k, v in tensors.items() if k.startswith(prefix)}


def small(tensors, meta):
  """Header: magic, sizes of the sections, number of chunks. Sections: layers, curves, parameters, extra, chunk sizes, chunks."""
  layers, params, chunks = [], [], []
  for op, name in meta['program']['layers']:
    layers.append(tensors[name].tobytes() if op == 'raw' else {'pointwise': pointwise, 'depthwise': depthwise, 'gelu': gelu}[op](fields(tensors, name)))
  for op, name in meta['program']['stream']:
    if op == 'matrix':
      made, param = matrix(fields(tensors, name), meta['slot'])
      chunks += made
      values = param
    else:
      group = fields(tensors, name)
      values = [group[k] for k in sorted(group, key=int)]
    for v in values:
      v = np.asarray(v, np.float32).reshape(-1)
      params.append(np.pad(v, (0, -len(v) % 32)))
  sizes = np.array([size(c) for c in chunks], np.uint32)
  sections = [b''.join(layers), tensors['curves'].tobytes(), np.concatenate(params).astype(np.float32).tobytes(),
              *(tensors[k].tobytes() for k in meta['program']['extra'])]
  table = np.pad(sizes, (0, -len(sizes) % 32)).tobytes()
  header = np.zeros(32, np.uint32)
  values = [meta['magic'], *map(len, sections), len(sizes), len(table)]
  header[:len(values)] = values
  return assemble([header.tobytes(), *sections, table, *(p for c in chunks for p in c)])


def big(tensors, meta):
  """Header: magic, size of the parameters, number of table entries, size of the weights, three parameter offsets, entries of the second table.
  Then the parameters, the table of (offset, size) of the weight chunks in the order of a frame, and the chunks."""
  params, data = [], []
  for op, name in meta['program']:
    if op in ('param', 'depthwise'):
      b = tensors[name].tobytes() if op == 'param' else depthwise_big(fields(tensors, name))
      params.append(b + bytes(-len(b) % 128))
    elif op == 'pieces':
      data += pieces(fields(tensors, name))
    elif op == 'narrow':
      data += narrow(fields(tensors, name), meta['slot'])
    elif op == 'matrix':
      data += matrix(fields(tensors, name), meta['slot'], planes_param=False)[0]
  params, table = b''.join(params), tensors['table'].astype(np.uint32).tobytes()
  h = np.zeros(32, np.uint32)
  h[:8] = meta['magic'], len(params), len(tensors['table']), sum(map(size, data)), *meta['offsets'], meta['second']
  return assemble([h.tobytes(), params, table, bytes(-len(table) % 128), *(p for c in data for p in c)])


def build(path):
  """The bytes that the DSP program loads (a memoryview), and the metadata. The bytes must have the SHA-256 of the metadata."""
  tensors, meta = read(path)
  if meta.get('format') != FORMAT:
    raise ValueError(f'{path} has format {meta.get("format")}, not {FORMAT}')
  model = (big if meta['kind'] == 'big' else small)(tensors, meta)
  if hashlib.sha256(model).hexdigest() != meta['dsp_sha256']:
    raise ValueError(f'{path} does not give the bytes of its DSP program')
  return model, meta
