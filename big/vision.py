"""Build the integer vision network layer by layer: writes vision.pt. Needs ranges.pt and policy.pt, 3584 calibration images and 16 GB of GPU memory."""

import copy, sys, time
import torch
import torch.nn.functional as F
from images import calibration_images, controls, files, sequences
from model import BLOCKS, SLICES, Big
from sim import best_steps, depthwise, double, gelu, matrix, mul15, norm, run, sat


class Moments:
  """Mean and covariance of codes d, and the covariance of an error e with them"""

  def __init__(self):
    self.n = 0

  def add(self, d, e=None):
    d = d.reshape(-1, d.shape[-1])
    if not self.n:
      self.mu0 = d.mean(0)
      self.s = self.H = self.C = self.se = 0
    f = d - self.mu0
    self.n += len(f)
    self.s = self.s + f.sum(0).double()
    self.H = self.H + f.T.contiguous() @ f
    if e is not None:
      e = e.reshape(-1, e.shape[-1])
      self.C = self.C + e.T.contiguous() @ f
      self.se = self.se + e.sum(0).double()

  def join(self, other):
    """The moments of both sets. They need the same mu0."""
    for k in ('n', 's', 'H', 'C', 'se'):
      setattr(self, k, getattr(self, k) + getattr(other, k))
    return self

  def done(self):
    m = (self.s / self.n).float()
    self.mean = self.mu0 + m
    self.H = self.H / self.n - m[:, None] * m[None]
    if torch.is_tensor(self.C):
      self.C = self.C / self.n - (self.se / self.n).float()[:, None] * m[None]
    return self


def solve(C, H, damp):
  """C (H + damp)^-1 on the CPU"""
  A = H.double().cpu()
  A.diagonal().add_(damp * A.diagonal().mean() + 1e-12)
  return torch.cholesky_solve(C.double().cpu().T, torch.linalg.cholesky(A)).T.float().to(C.device)


class Builder:
  # Layers with 16-bit weights: WIDE as twice the inputs, DOUBLE as two passes of the matrix engine
  WIDE, DOUBLE = ('stem', 'stages.1.downsample', 'stages.2.downsample', 'head'), ('stages.0.blocks',)

  def __init__(self, big, ranges, feature_step, margin=1.4, pz=0.5, span=512, codes=4000, step_rounds=800, log=print, bs=32):
    self.m, self.margin, self.pz, self.log, self.bs, self.span, self.codes, self.step_rounds, self.feature_step = (
      big,
      margin,
      pz,
      log,
      bs,
      span,
      codes,
      step_rounds,
      feature_step,
    )
    self.r = {k: {a: b.to(big.d) for a, b in v.items()} for k, v in ranges.items()}
    self.layers = {}

  def steps(self, name, step=None):
    """Steps and scale of a layer norm"""
    i, o = self.r['in.' + name], self.r['out.' + name]
    peak = i['peak']
    top = peak.max()
    if 'stem' in name:
      step = (top * self.margin / 32767) * (peak.clamp(min=top * 1e-4) / top) ** self.pz
    elif step is None:
      g = self.m.w[name + '.weight'].abs().clamp(min=1e-4)
      low = peak * self.margin / 32767
      start = (g * o['peak']).clamp(min=1e-4) ** self.pz / g  # inputs with similar steps after the weights of the norm
      start = start * (low / start).max()
      W = self.m.w[name.removesuffix('norm') + 'mlp.fc1.weight']
      fine = any(k in name for k in self.DOUBLE)  # 16-bit weights
      step = (
        start.clamp(min=low, max=low * 32767 / self.codes)
        if fine
        else best_steps((W * g).abs(), o['variance'], low, low * 32767 / self.codes, start, rounds=self.step_rounds)
      )
      step = step.clamp(min=step.max() / self.span)
    return norm(step, (o['peak'] / step).max() * self.margin / 32767, i['invsd'], i['high'], i['low'])

  def matrix(self, name, stream, K, bias, step_out, zero=0.0, learn=False):
    """stream(): pairs (input codes, wanted output values). Returns the layer and its relative error.
    learn: change the weights so that they also remove earlier errors, as far as that works on other drives"""
    wide16 = any(k in name for k in self.WIDE)
    step_out = torch.as_tensor(step_out, device=K.device).float().expand(len(K))
    low = (-32768 - zero) * step_out
    M, other = Moments(), Moments()
    for j, (d, t) in enumerate(stream()):
      error = (t - (d.reshape(-1, d.shape[-1]) @ K.T.contiguous()).reshape(*d.shape[:-1], -1) - bias) * (t > low) if learn else None
      if learn and j >= self.batches * 3 // 4:
        if not other.n:
          other.mu0, other.n, other.s, other.H, other.C, other.se = M.mu0, 1e-9, 0, 0, 0, 0
        other.add(d, error)
      else:
        M.add(d, error)
    if learn:
      both = copy.copy(M).join(other)
      M.done(), other.done()
      scores, valid_damps = [torch.zeros(len(K), device=K.device)], []
      for k in (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0, 3.0, 10.0):
        try:
          D = solve(M.C, M.H, k)
        except torch._C._LinAlgError:
          continue
        valid_damps.append(k)
        scores.append(((D @ other.H) * D).sum(1) - 2 * (D * other.C).sum(1))
      best_idx = torch.stack(scores).argmin(0)
      M = both.done()
      D_all = torch.zeros_like(K)
      for idx, k in enumerate(valid_damps, 1):
        mask = best_idx == idx
        if mask.any():
          D_all[mask] = solve(M.C[mask], M.H, k)
      mean_e = (M.se / M.n).float()
      K = K + D_all
      bias = bias - D_all @ M.mean + torch.where(best_idx > 0, mean_e, torch.zeros_like(mean_e))
    else:
      M.done()
    two = any(k in name for k in self.DOUBLE)
    L = double(K, bias, step_out, M.mean, zero, M.H) if two else matrix(K, bias, step_out, M.H, M.mean, wide16, zero)
    self.layers[name] = L
    n = 0
    s = 0
    for d, t in stream():
      t = t / L.step + zero
      ok = t > -32767
      s = s + ((L.run(d) - t) * ok).flatten(0, -2).sum(0).double()
      n = n + ok.flatten(0, -2).sum(0)
    if two:
      L.bl = L.bl - torch.round(s / n.clamp(min=1) / L.S.double())
    else:
      L.b = L.b - torch.round(s / n.clamp(min=1) / (L.S.double() * 256))
    num = den = 0
    for j, (d, t) in enumerate(stream()):
      if j % 4:
        continue
      e = (L.run(d) - zero) * L.step - t.maximum(low)
      num += e.pow(2).sum().item()
      den += t.pow(2).sum().item()
    return L, 100 * (num / den) ** 0.5

  def build(self, img):
    m, e, r, w = self.m, 'vision.encoder.', self.r, self.m.w
    t0 = time.monotonic()
    bs = self.bs
    n = len(img)
    parts = [slice(i, min(n, i + bs)) for i in range(0, n, bs)]
    self.batches = len(parts)
    nm = self.steps(e + 'stem.1')
    self.layers['stem.1'] = nm
    K = w[e + 'stem.0.weight'] / 63.75 / 256
    pix = lambda s: m.patches(img[s].to(m.d).float().permute(0, 2, 3, 1), 4).flatten(1, 2)
    L, err = self.matrix(
      'stem.0',
      lambda: ((p * 256 - 32768, m.linear(e + 'stem.0', (p - 127.5) / 63.75)) for p in map(pix, parts)),
      K,
      w[e + 'stem.0.bias'] + K.sum(1) * (32768 - 127.5 * 256),
      nm.step,
    )
    h, v = 32, 64
    peaks = lambda s: torch.stack([r[f'x.s{s}.b{i}']['peak'] for i in range((3, 3, 27, 3)[s])]).amax(0)
    g, beta = w[e + 'stem.1.weight'], w[e + 'stem.1.bias']
    sx = torch.maximum(
      torch.maximum(peaks(0), r['out.' + e + 'stem.1']['peak'] * g.abs() + beta.abs()) * self.margin / 32767, g.abs() * nm.tau * nm.step * 1.0001
    )
    self.layers['stem.x'] = ((torch.round(g * nm.tau * nm.step / sx * 32768), torch.round((beta - g * nm.center) / sx)), sx)
    a, b = self.layers['stem.x'][0]
    X, D = (torch.empty(n, h * v, 256, device=m.d, dtype=k) for k in (torch.float32, torch.int16))
    for s in parts:
      p = pix(s)
      X[s] = m.norm(e + 'stem.1', m.linear(e + 'stem.0', (p - 127.5) / 63.75))
      D[s] = sat(mul15(nm.run(L.run(p * 256 - 32768)), a) + b).short()
    rel = lambda: 100 * (sum((D[s] * sx - X[s]).pow(2).sum().item() for s in parts) / sum(X[s].pow(2).sum().item() for s in parts)) ** 0.5
    self.log(f'stem {err:.3f} | residual {rel():.3f} %')
    for s, b in BLOCKS:
      C = 256 << s
      line = ''
      if b == 0 and s:
        name = f'stages.{s}.downsample.'
        n0 = e + name + '0'
        nm = self.steps(n0, sx)
        self.layers[name + '0'] = nm
        sh = lambda x: m.patches(x.reshape(-1, h, v, x.shape[-1]), 2).flatten(1, 2)
        fi = lambda q: sh(nm.run(D[q].float()))
        ff = lambda q: m.linear(e + name + '1', sh(m.norm(n0, X[q])))
        o = r['lin.' + e + name + '1']
        sx = torch.maximum(peaks(s), o['top'].maximum(o['low'])) * self.margin / 32767
        g, beta = (w[n0 + k].repeat_interleave(4) for k in ('.weight', '.bias'))
        W = w[e + name + '1.weight']
        L, err = self.matrix(
          name + '1',
          lambda: ((fi(q), ff(q)) for q in parts),
          W * g * (nm.tau * nm.step).repeat_interleave(4),
          w[e + name + '1.bias'] + nm.bias(W, g, beta),
          sx,
          learn=True,
        )
        line = f'downsample {err:.3f} '
        X2, D2 = (torch.empty(n, h * v // 4, C, device=m.d, dtype=k) for k in (torch.float32, torch.int16))
        for q in parts:
          D2[q] = L.run(fi(q)).short()
          X2[q] = ff(q)
        X, D, h, v = X2, D2, h // 2, v // 2
        del X2, D2
      name = f'stages.{s}.blocks.{b}.'
      nn = e + name + 'norm'
      nm = self.steps(nn)
      dw = depthwise(w[e + name + 'conv_dw.weight'], w[e + name + 'conv_dw.bias'], sx, nm.step)
      fdw = lambda q: m.depthwise(e + name + 'conv_dw', X[q].reshape(-1, h, v, C)).flatten(1, 2)
      er = sum((dw.run(D[q].float(), h, v) - fdw(q) / nm.step).sum((0, 1)).double() for q in parts) / n / (h * v)
      dw.bias = dw.bias - torch.round(er * 2.0**dw.shift).float()
      self.layers[name + 'conv_dw'], self.layers[name + 'norm'] = dw, nm
      ni = lambda q: nm.run(dw.run(D[q].float(), h, v))
      nf = lambda q: m.norm(nn, fdw(q))
      st = nm.tau * nm.step
      g, beta = w[nn + '.weight'], w[nn + '.bias']
      fc1, fc2 = e + name + 'mlp.fc1', e + name + 'mlp.fc2'
      top = r['lin.' + fc1]['top'].clamp(min=0.5)
      order = top.argsort(descending=True)
      tile = top[order].reshape(-1, 32).amax(1)
      p = torch.floor(torch.log2(32767 / (tile * self.margin))).clamp(8, 13)
      p = p.repeat_interleave(32)
      W, B = w[fc1 + '.weight'][order], w[fc1 + '.bias'][order]
      L1, e1 = self.matrix(name + 'mlp.fc1', lambda: ((ni(q), m.product(nf(q), W, B)) for q in parts), W * g * st, B + nm.bias(W, g, beta), 2.0**-p)
      gm = w[e + name + 'gamma'].reshape(-1)
      W2, B2 = w[fc2 + '.weight'][:, order] * gm[:, None], w[fc2 + '.bias'] * gm
      low = 2.0**-p
      fine = any(k in fc2 for k in self.DOUBLE)
      e2 = r['lin.' + fc2]['variance'][order].clamp(min=1e-9)
      ge = gelu(
        p,
        low.clamp(min=2.0**-11) if fine else best_steps(W2.abs(), e2, low, low.clamp(min=2.0**-8), low.clamp(min=2.0**-11), 3 * 127**2, rounds=self.step_rounds),
      )
      self.layers[name + 'gelu'] = ge
      gi = lambda q: ge.run(L1.run(ni(q)))
      bf = lambda q: m.product(F.gelu(m.product(nf(q), W, B)), W2, B2)
      K = W2 * ge.step
      L2, e2 = self.matrix(name + 'mlp.fc2', lambda: ((gi(q), bf(q) + X[q] - D[q] * sx) for q in parts), K, B2 - K @ ge.zero, sx, learn=True)
      for q in parts:
        y = L2.run(gi(q))
        X[q] += bf(q)
        D[q] = sat(D[q] + y).short()
      dw.full = None
      m.filters.clear()
      self.log(f'{line}{name:20s} fc1 {e1:.3f} fc2 {e2:.3f} | residual {rel():.3f} %   {time.monotonic() - t0:.0f} s')
    n0 = e + 'head.norm'
    nm = self.steps(n0, sx)
    self.layers['head.norm'] = nm
    step = self.feature_step.to(m.d)
    g, beta = w[n0 + '.weight'], w[n0 + '.bias']
    W = w[e + 'head.fc.weight']
    L, err = self.matrix(
      'head.fc',
      lambda: ((nm.run(D[q].float()), m.linear(e + 'head.fc', m.norm(n0, X[q]))) for q in parts),
      W * g * (nm.tau * nm.step),
      w[e + 'head.fc.bias'] + nm.bias(W, g, beta),
      step,
      learn=True,
    )
    self.layers['feature_step'] = step
    self.log(f'features {err:.3f} % on the calibration images')
    return self.layers


def evaluate(m, L, paths):
  s = sequences(paths[::4], 2)
  f = lambda g: torch.cat([g(x) for x in s.flatten(0, 1).split(36)]).reshape(len(s), 9, 32, 512)
  F0 = f(m.vision)
  c = controls(len(s), m.d)
  Y0 = m.policy(F0, *c)
  F1 = f(lambda x: run(L, x, m.d))
  e = m.policy(F1, *c) - Y0
  print(
    f'test images: features {100 * (F1 - F0).norm() / F0.norm():.3f} %  outputs {100 * e.norm() / Y0.norm():.3f} %  lat max {e[:, 2062].abs().max():.4f} rms {e[:, 2062].pow(2).mean().sqrt():.4f} acc rms {e[:, 2063].pow(2).mean().sqrt():.4f} max {e[:, 2063].abs().max():.4f} | '
    + ' '.join(f'{k[:9]}:{100 * (e[:, a:b].norm() / Y0[:, a:b].norm()):.2f}' for k, (a, b) in SLICES.items())
  )


if __name__ == '__main__':
  with torch.no_grad():
    m = Big(device=sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    L = Builder(m, torch.load('ranges.pt'), torch.load('policy.pt', weights_only=False, map_location='cpu')['feature_step']).build(calibration_images(3584))
    torch.save(L, 'vision.pt')
    evaluate(m, L, files('test'))
