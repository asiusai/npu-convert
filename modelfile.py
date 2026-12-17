"""Read and write the model files of the NPU: safetensors files with JSON metadata values. Needs only NumPy."""
import json
import mmap
from pathlib import Path

import numpy as np

DTYPES = {'I8': np.int8, 'U8': np.uint8, 'I16': np.int16, 'U16': np.uint16, 'I32': np.int32, 'U32': np.uint32, 'I64': np.int64,
          'F32': np.float32, 'F64': np.float64}
NAMES = {np.dtype(v): k for k, v in DTYPES.items()}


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


def write(path, tensors, metadata):
  """Write a safetensors file. The metadata values are stored as JSON strings."""
  header, offset, parts = {}, 0, []
  for name, t in tensors.items():
    t = np.asarray(t, order="C")
    header[name] = {'dtype': NAMES[t.dtype], 'shape': list(t.shape), 'data_offsets': [offset, offset + t.nbytes]}
    parts.append(t.tobytes())
    offset += t.nbytes
  header['__metadata__'] = {k: json.dumps(v, separators=(',', ':')) for k, v in metadata.items()}
  text = json.dumps(header, separators=(',', ':')).encode()
  text += b' ' * (-len(text) % 8)
  Path(path).write_bytes(len(text).to_bytes(8, 'little') + text + b''.join(parts))
