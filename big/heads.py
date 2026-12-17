"""8-bit weights for the output networks: writes heads.pt. Their last layers keep 16 bits."""

import sys
import torch
from images import mixed_controls
from model import Big
from policy import compare, features, outputs
from sim import SCALES, best_steps, rounded


class Catch(Big):
  """Keeps the inputs of the output networks"""

  seen = None

  def linear(self, name, x):
    if self.seen is not None and ('hydra' in name or 'point_policy' in name):
      self.seen.setdefault(name, []).append(x.reshape(-1, x.shape[-1]).clone())
    return super().linear(name, x)


if __name__ == '__main__':
  with torch.no_grad():
    m = Catch(device=sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    f, t = features(m, 'calibration', 4), features(m, 'test', 2)
    m.filters.clear()
    torch.cuda.empty_cache()
    seen = m.seen = {}
    outputs(m, f, mixed_controls(len(f), m.d))
    m.seen = None
    c = mixed_controls(len(t), m.d, 1)
    Y = outputs(m, t, c)
    full, saved = m.w, {}
    m.w = dict(full)
    for k, v in seen.items():
      if 'final' in k:
        continue
      x = torch.cat(v)
      W = full[k + '.weight']
      one = torch.ones_like(x[0])
      s = best_steps(W.abs(), x.var(0).clamp(min=1e-12), one / 100, one * 100, one)  # the DSP divides the inputs by them
      s = s / s.max()
      x = x / s
      mu = x.mean(0)
      H = (x - mu).T @ (x - mu) / len(x)
      r = (W * s).abs().amax(1).clamp(min=1e-12) / 127
      q, r = rounded(W * s, H, [r * c for c in SCALES], 3e-2)
      bias = -((q * r[:, None] - W * s) @ mu)
      saved[k] = dict(q=q.cpu(), r=r.cpu(), bias=bias.cpu(), s=s.cpu())
      m.w[k + '.weight'] = q * r[:, None] / s
      m.w[k + '.bias'] = full.get(k + '.bias', torch.zeros(len(W), device=m.d)) + bias
    torch.save(saved, 'heads.pt')
    compare('test images', outputs(m, t, c), Y)
