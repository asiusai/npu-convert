"""Compare the big driving model on the DSP with full precision: score.py OUTPUTS DRIVE.npz...

DRIVE.npz: drive files of ../export_images.py from drives that the conversion did not see. OUTPUTS: the folder of openpilot's
check_npu.py --drives for the same files on a device with BigModel on. Prints one line for each folder of drive files, and one for all.
"""

import sys
from pathlib import Path
import numpy as np
import torch
from model import SLICES, Big

MAX_ERROR, MAX_LATERAL = 0.5, 0.05  # percent of all outputs, and m/s^2
WARM = 36  # frames until the policy has its full history


def full_precision(m, data):
  """planes: (frames, 2, 6, 128, 256). Everything before the first frame is zero."""
  x, pulses = torch.from_numpy(data['planes']), torch.from_numpy(data['desire'])
  p, n = torch.cat([torch.zeros_like(x[:4]), x]), len(x)
  img = torch.stack([p[:-4], p[4:]], 2).reshape(n, 24, 128, 256)
  f = torch.cat([m.vision(b) for b in img.split(40)])
  f = torch.cat([torch.zeros(32, 32, 512, device=m.d), f])
  # The desire of a frame: the pulses of the last 132 frames in 33 groups of four
  desire = torch.cat([torch.zeros(131, 8), pulses]).unfold(0, 132, 1).permute(0, 2, 1).reshape(n, 33, 4, 8).amax(2).to(m.d)
  traffic, delays = (torch.from_numpy(data[k]).to(m.d)[None].repeat(n, 1) for k in ('traffic_convention', 'action_t'))
  y = []
  for i in range(0, n, 40):
    k = min(40, n - i)
    y.append(m.policy(torch.stack([f[i + j : i + j + 33 : 4] for j in range(k)]), desire[i : i + k], traffic[i : i + k], delays[i : i + k]))
  return torch.cat(y).cpu().numpy().astype(float)


def show(title, y, full):
  e = y - full
  error, lateral = 100 * np.linalg.norm(e) / np.linalg.norm(full), np.abs(e[:, 2062]).max()
  print(f'{title}: {len(y)} frames, error of all outputs {error:.3f} %, lateral acceleration error max {lateral:.4f} rms {e[:, 2062].std():.4f} m/s^2', flush=True)
  return error < MAX_ERROR and lateral < MAX_LATERAL


if __name__ == '__main__':
  outputs, groups = Path(sys.argv[1]), {}
  with torch.no_grad():
    m = Big()
    for path in map(Path, sys.argv[2:]):
      with np.load(path) as data:
        groups.setdefault(path.parent.name, []).append((np.load(outputs / f'{path.stem}.npy')[WARM:].astype(float), full_precision(m, data)[WARM:]))
  for name, pairs in groups.items() if len(groups) > 1 else ():
    show(name, *(np.concatenate(v) for v in zip(*pairs)))
  y, full = (np.concatenate(v) for v in zip(*(pair for pairs in groups.values() for pair in pairs)))
  good = show('all', y, full)
  print(' '.join(f'{k}:{100 * np.linalg.norm((y - full)[:, i:j]) / np.linalg.norm(full[:, i:j]):.2f}' for k, (i, j) in SLICES.items()))
  sys.exit(0 if good else 1)
