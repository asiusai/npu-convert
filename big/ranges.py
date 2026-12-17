"""Ranges of every tensor of the vision network that the DSP stores: writes ranges.pt"""

import torch
from images import files, images
from model import Big


class Ranges(Big):
  def add(self, key, **v):
    r = self.r.setdefault(key, {})
    for k, x in v.items():
      r[k] = torch.maximum(r[k], x) if k in r else x

  def sums(self, key, x):
    x, s = x.flatten(0, -2), self.s.setdefault(key, [0, 0, 0])
    s[0], s[1], s[2] = s[0] + len(x), s[1] + x.sum(0).double(), s[2] + x.pow(2).sum(0).double()

  def norm(self, name, x):
    if name.startswith('vision'):
      d = tuple(range(x.ndim - 1))
      mu = x.mean(-1, keepdim=True)
      sd = (x.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
      n = (x - mu) / sd
      self.add('in.' + name, peak=x.abs().amax(d), invsd=(1 / sd).max(), high=(mu / sd).max(), low=(-mu / sd).max())
      self.add('out.' + name, peak=n.abs().amax(d))
      self.sums('out.' + name, n)
    return super().norm(name, x)

  def linear(self, name, x):
    y = super().linear(name, x)
    if name.startswith('vision'):
      d = tuple(range(y.ndim - 1))
      self.add('lin.' + name, top=y.amax(d), low=-y.amin(d))
      if name.endswith('fc2'):
        self.sums('lin.' + name, x)  # the variance belongs to the input
    return y

  def done(self, name, x):
    self.add('x.' + name, peak=x.abs().amax((0, 1, 2)))
    return x


if __name__ == '__main__':
  paths = files('calibration')
  with torch.no_grad():
    m = Ranges()
    m.r, m.s = {}, {}
    for i in range(0, len(paths), 60):
      for x in images(paths[i : i + 60], (0, 8)).split(32):
        m.vision(x)
  for k, (count, first, second) in m.s.items():
    m.r[k]['variance'] = (second / count - (first / count) ** 2).float()
  torch.save({k: {a: b.cpu() for a, b in v.items()} for k, v in m.r.items()}, 'ranges.pt')
