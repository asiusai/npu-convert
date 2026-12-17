"""The transformers of the policy in the integer arithmetic of the DSP, and the builder of their layers: writes policy.pt.
Codes are signed, as in sim.py."""

import math, os, sys
import numpy as np
import torch
import torch.nn.functional as F
from images import files, mixed_controls, sequences
from model import SLICES, Big
from sim import double, gelu, gelu_tanh_h, mul15, norm, root, sat, split, statistic_weights, up, wide
from vision import Moments

MARGIN = 1.30
FEATURE_MARGIN = 1.4


def exp_table():
  """2^-f on 0..1 as a polynomial of degree 3, in units of 2^-15"""
  x = (1 - np.cos(np.pi * (np.arange(4000) + 0.5) / 4000)) / 2
  w = 2.0**x / (x * (1 - x) + 1e-4) ** 0.25
  c = np.linalg.lstsq(np.stack([x**k for k in range(4)], 1) * w[:, None], 2.0**-x * w, rcond=None)[0]
  return torch.tensor(np.round(c * 32767))


class QK:
  """Norm of queries or keys: the weights already remove the mean of a head. out = (d * G) >> R + B"""

  def run(self, d):  # (..., 8, 64)
    r = mul15(d, self.f)
    y = root((wide(r) * wide(r)).sum(-1).float() * (1.0 / 64) + self.eps)
    G = torch.round(y * self.kg).clamp(-32767, 32767)
    return sat(sat(torch.floor((wide(d) * G[..., None] + 2.0 ** (self.R - 1)) / 2.0**self.R)) + self.B).float()


def softmax(s, shift, T):
  """Rows of score codes (..., i, j) to weights 0..65535. One code is 2^-shift octaves."""
  seen = torch.isfinite(s)
  s = torch.where(seen, s, -32768.0)
  m = s.amax(-1, keepdim=True)
  d = m - s
  n = torch.floor(d / 2.0**shift).clamp(max=15)
  f = d - torch.floor(d / 2.0**shift) * 2.0**shift
  f = f * 2.0 ** (10 - shift)
  f = f * 32
  E = mul15(mul15(mul15(T[3], f) + T[2], f) + T[1], f) + T[0]
  E = torch.floor(E / 2.0**n)
  E = torch.where(seen, E, 0.0)
  total = wide(E).sum(-1, keepdim=True).float()
  y = root(total)
  inv = y * y
  e = torch.floor(torch.log2(total))
  g = torch.round(inv * 2.0 ** (e + 15)).clamp(max=65535)  # 2^15 .. 2^16 (or 2^14 .. 2^15 after rounding)
  return torch.floor((wide(E) * g + 2.0 ** (e - 2)) / 2.0 ** (e - 1)).clamp(max=65535).float()


class Attention:
  def run(self, x, last=False):
    n, t, _ = x.shape
    y = self.attn.run(self.norm.run(x))
    q, k, v = (y[..., 512 * i : 512 * (i + 1)].reshape(n, t, 8, 64).transpose(1, 2) for i in range(3))
    q, k, v = self.qn.run(q), self.kn.run(k).clamp(max=32639), v.clamp(max=32639)  # the high byte of the code + 128 must fit
    if last:
      q = q[:, :, -32:]
    khi = torch.floor((k + 128) / 256).clamp(-128, 127)
    klo = k - 256 * khi
    qlo = torch.floor((q + 128) / 256)
    D = wide(q) @ wide(khi).transpose(-1, -2) + wide(qlo) @ wide(klo).transpose(-1, -2)
    u = torch.floor(D / 256) + self.b
    s = (torch.floor(torch.floor(u * 2.0 ** (self.e - 8)) * (1024 + self.m) / 2.0**18).clamp(0, 65535) - 32768).float()
    mask = torch.ones(t, t, dtype=torch.bool, device=x.device).tril()[-q.shape[2] :]
    P = softmax(s.masked_fill(~mask, -torch.inf), self.shift, self.T)
    vhi = torch.floor((v + 128) / 256).clamp(-128, 127)
    vlo = v - 256 * vhi
    Plo = torch.floor((P + 128).clamp(max=65535) / 256)
    D = wide(P) @ wide(vhi) + wide(Plo) @ wide(vlo)
    o = sat(torch.floor(D / 256)).float()
    return sat(x[:, -q.shape[2] :] + self.proj.run(o.transpose(1, 2).flatten(2)))


class Mlp:
  def run(self, x):
    return sat(x + self.proj.run(self.gelu.run(self.fc.run(self.norm.run(x)))))


class PolicyBuilder:
  def __init__(self, big, pz=1.0, span=512, margin=MARGIN, feature_margin=FEATURE_MARGIN, log=print):
    self.m, self.pz, self.span, self.margin, self.feature_margin, self.log, self.L = big, pz, span, margin, feature_margin, log, {}

  def steps(self, peak, margin=None):
    top = peak.max()
    s = top * (self.margin if margin is None else margin) / 32767 * (peak.clamp(min=top * 1e-3) / top) ** self.pz
    return s.clamp(min=s.max() / self.span)

  def norm(self, name, X, step):
    mu, sd = X.mean(-1, keepdim=True), (X.var(-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
    peak = ((X - mu) / sd).abs().flatten(0, -2).amax(0)
    return norm(step, (peak / step).max() * self.margin / 32767, 1.5 / sd.min(), (mu / sd).max(), (-mu / sd).max())

  def matrix(self, name, d, K, bias, step_out, target, last_only_bias=False):
    M = Moments()
    [M.add(b) for b in d.split(64)]
    M.done()
    step_out = torch.as_tensor(step_out, device=K.device).float().expand(len(K))
    L = double(K, bias, step_out, M.mean, 0.0, M.H)
    run = lambda: torch.cat([L.run(b) for b in d.split(64)])
    y0 = run()
    t_b = (target[:, -1:] if last_only_bias else target) / L.step
    y_b = y0[:, -1:] if last_only_bias else y0
    ok = t_b > -32767
    e = ((y_b - t_b) * ok).flatten(0, -2).sum(0).double() / ok.flatten(0, -2).sum(0).clamp(min=1)
    L.bl = L.bl - torch.round(e / L.S.double())
    y = run()
    t = target / L.step
    ok_all = t > -32767
    self.err = 100 * (((y - t) * ok_all * L.step).norm() / target.norm()).item()
    return L, y

  def mlp(self, name, d, X, step, is_last=False):
    """d: residual codes. X: the same in floating point. Returns both after the layer."""
    m, w = self.m, self.m.w
    r = Mlp()
    r.norm = self.norm(name, X, step)
    N = r.norm.run(d)
    g, beta = w[name + '.norm.weight'], w[name + '.norm.bias']
    Y = m.norm(name + '.norm', X)
    t = r.norm.tau * r.norm.step
    W, B = w[name + '.c_fc.weight'], w.get(name + '.c_fc.bias', 0.0)
    H = m.product(Y, W) + B
    top = H.flatten(0, -2).amax(0).clamp(min=0.5)
    order = top.argsort(descending=True)
    tile = top[order].reshape(-1, 32).amax(1)
    p = torch.floor(torch.log2(32767 / (tile * self.margin))).clamp(8, 13).repeat_interleave(32)
    W = W[order]
    B = B[order] if torch.is_tensor(B) else torch.zeros(len(W), device=m.d)
    r.fc, h = self.matrix(name + '.c_fc', N, W * g * t, B + r.norm.bias(W, g, beta), 2.0**-p, H[..., order])
    e1 = self.err
    r.gelu = gelu(p, (2.0**-p).clamp(min=2.0**-11), gelu_tanh_h)
    G = torch.cat([r.gelu.run(b) for b in h.split(64)])
    W, B = w[name + '.c_proj.weight'][:, order], w.get(name + '.c_proj.bias', torch.zeros(512, device=m.d))
    T = m.product(F.gelu(H[..., order], approximate='tanh'), W, B)
    K = W * r.gelu.step
    r.proj, y = self.matrix(name + '.c_proj', G, K, B - K @ r.gelu.zero, step, T + (X - d * step), last_only_bias=is_last)
    self.L[name] = r
    X = X + T
    d = sat(d + y)
    self.log(f'{name:60s} fc {e1:.3f} proj {self.err:.3f} | residual {100 * ((d * step - X).norm() / X.norm()).item():.3f} %')
    return d, X

  def attention(self, name, d, X, step, last):
    m, w = self.m, self.m.w
    a = Attention()
    a.norm = self.norm(name, X, step)
    N = a.norm.run(d)
    g, beta = w[name + '.norm.weight'], w[name + '.norm.bias']
    t = a.norm.tau * a.norm.step
    n, T_, _ = X.shape
    W, B = w[name + '.c_attn.weight'].clone(), w[name + '.c_attn.bias'].clone()
    steps = torch.zeros(1536, device=m.d)
    Y = m.norm(name + '.norm', X)
    q8 = lambda x: x.reshape(n, T_, 8, 64)
    for i, side in enumerate(('q', 'k')):
      gn, bn = w[f'{name}.{side}_norm.weight'], w[f'{name}.{side}_norm.bias']
      s = slice(512 * i, 512 * i + 512)
      Wh, Bh = W[s].reshape(8, 64, -1), B[s].reshape(8, 64)
      sign = torch.where(gn < 0, -1.0, 1.0)
      W[s] = ((Wh - Wh.mean(1, keepdim=True)) * sign[None, :, None]).reshape(512, -1)
      B[s] = ((Bh - Bh.mean(1, keepdim=True)) * sign).reshape(-1)
      c = q8(m.product(Y, W[s], B[s]))
      ga = gn.abs().clamp(min=1e-3)
      kappa = (c.abs().flatten(0, 2).amax(0) * ga).max() * self.margin / 32767
      st = kappa / ga
      steps[s] = st.repeat(8)
      sd = (c.pow(2).mean(-1) + 1e-5).sqrt()
      out = c / sd[..., None] * ga + bn
      unit = out.abs().max() * self.margin / 32767  # value per code after the norm
      f = QK()
      f.f, u = statistic_weights(st)
      f.eps = (1e-5 / u**2).float()
      gain = kappa / unit / u
      f.unit = unit
      need = (1 / sd.min() * kappa / unit * 1.5).item()
      f.R = min(15, math.floor(math.log2(32767 / need)))
      f.kg = (gain * 2.0**f.R).float()
      f.B = torch.round(bn / unit)
      setattr(a, side + 'n', f)
    V = m.product(Y, W[1024:], B[1024:])
    steps[1024:] = V.abs().flatten(0, 1).amax(0).clamp(min=1e-4) * self.margin / 32767
    full = m.product(Y, W, B)
    a.attn, y = self.matrix(name + '.c_attn', N, W * g * t, B + a.norm.bias(W, g, beta), steps, full)
    del N
    e1 = self.err
    # scores: choose the unit of the queries so that the scale is exact
    Q, Kf = (
      m.norm(
        f'{name}.{s}_norm', q8(m.product(Y, w[name + '.c_attn.weight'][512 * i : 512 * i + 512], w[name + '.c_attn.bias'][512 * i : 512 * i + 512]))
      ).transpose(1, 2)
      for i, s in enumerate('qk')
    )
    peak = max((qb @ kb.transpose(-1, -2)).abs().max().item() for qb, kb in zip(Q.split(16), Kf.split(16))) / 8
    a.shift = 10 if peak * 1.2 < 32767 * math.log(2) / 1024 else 9 if peak * 1.2 < 32767 * math.log(2) / 512 else 8
    cs = math.log(2) / 2**a.shift
    S = torch.tensor(256 * a.qn.unit.item() * a.kn.unit.item() / 8 / cs, dtype=torch.float64)
    S2 = up(S)
    ratio = (S2 / S).item()
    a.qn.unit = a.qn.unit * ratio
    a.qn.kg = a.qn.kg / ratio
    a.qn.B = torch.round(a.qn.B / ratio)
    e, mm = split(S2)
    a.e, a.m = e.item(), mm.item()
    a.b = round((32768.5) / (S2.item() * 256) + 0.5)
    a.T = exp_table().float().to(m.d)
    # output projection: the input is in the steps of the values
    v = q8(full[..., 1024:]).transpose(1, 2)
    del full, Y
    qf = Q[:, :, -32:] if last else Q
    mask = torch.ones(T_, T_, dtype=torch.bool, device=m.d).tril()[-qf.shape[2] :]
    O = (
      torch
      .cat([((qb @ kb.transpose(-1, -2) / 8).masked_fill(~mask, -torch.inf).softmax(-1) @ vb) for qb, kb, vb in zip(qf.split(16), Kf.split(16), v.split(16))])
      .transpose(1, 2)
      .flatten(2)
    )
    del Q, Kf, v

    class Keep:  # catch the input of the projection
      def run(s_, o):
        s_.o = o
        return torch.zeros_like(o)

    keep = Keep()
    a.proj = keep
    od = []
    for b in d.split(16):
      a.run(b, last)
      od.append(keep.o)
    od = torch.cat(od)
    so = steps[1024:]
    eo = 100 * ((od * so - O).norm() / O.norm()).item()
    W = w[name + '.c_proj.weight']
    B = w[name + '.c_proj.bias']
    T = m.product(O, W, B)
    d_sl, X_sl = d[:, -qf.shape[2] :], X[:, -qf.shape[2] :]
    a.proj, y = self.matrix(name + '.c_proj', od, W * so, B, step, T + (X_sl - d_sl * step), last_only_bias=last)
    self.L[name] = a
    X = X_sl + T
    d = sat(d_sl + y)
    self.log(
      f'{name:60s} attn {e1:.3f} out {eo:.3f} proj {self.err:.3f} | residual {100 * ((d * step - X).norm() / X.norm()).item():.3f} %  scores up to {peak:.0f}, shift {a.shift}'
    )
    return d, X

  def _encode_controls(self, t, desire, traffic, action_t):
    m = self.m
    E = torch.stack([desire[:, i : i + 25].flatten(1) for i in range(9)], 1)
    E = m.linear(t + 'desire_encoder.net.2', F.silu(m.linear(t + 'desire_encoder.net.0', E)))
    for k, v in (('traffic_encoder', traffic), ('action_t_encoder', action_t)):
      E = E + m.linear(f'{t}{k}.net.2', F.silu(m.linear(f'{t}{k}.net.0', v)))[:, None]
    return E

  def build(self, f, desire, traffic, action_t, f_peaks=None):
    """f: features (n, 9, 32, 512). Optional f_peaks (CPU or GPU tensor): wider window set for peak estimation."""
    m, w = self.m, self.m.w
    src = f if f_peaks is None else f_peaks
    peak = torch.zeros(512, device=m.d)
    for b_src in src.split(64):
      b = b_src.to(m.d)
      peak = torch.maximum(peak, b.abs().flatten(0, 2).amax(0))
      for side in ('off_policy', 'on_policy'):
        x = b
        for k in ('mlp1', 'mlp2'):
          x = m.mlp(f'{side}.temporal_summarizer.{k}', x)
          peak = torch.maximum(peak, x.abs().flatten(0, 2).amax(0))
    fs = self.steps(peak, margin=self.feature_margin)
    self.L['feature_step'] = fs
    D = torch.round(sat(f / fs))
    c_peaks = (desire, traffic, action_t) if f_peaks is None else mixed_controls(len(f_peaks), m.d)
    for side in ('off_policy', 'on_policy'):
      t = side + '.temporal_summarizer.'
      d, X = D.flatten(1, 2), f.flatten(1, 2)
      for k in ('mlp1', 'mlp2'):
        d, X = self.mlp(t + k, d, X, fs)
      E = self._encode_controls(t, desire, traffic, action_t)
      pos = (w[t + 'pos'] + w[t + 'spatial_pos_embedding.weight']).flatten(0, 1)
      X = X + pos + E.repeat_interleave(32, 1)
      peak = torch.zeros(512, device=m.d)
      for b_src, *cb in zip(src.split(64), *(x.split(64) for x in c_peaks)):
        b = b_src.to(m.d)
        x = m.summary(side, b).flatten(1, 2)
        x = x + pos + self._encode_controls(t, *cb).repeat_interleave(32, 1)
        peak = torch.maximum(peak, x.abs().flatten(0, 1).amax(0))
        for i in range(4):
          for k in ('attention', 'mlp'):
            x = (m.attention if k == 'attention' else m.mlp)(*((f'{t}transformer.layers.{i}.{k}', x) + ((False,) if k == 'attention' else ())))
            peak = torch.maximum(peak, x.abs().flatten(0, 1).amax(0))
      sx = torch.maximum(self.steps(peak), fs * 1.0001)
      self.L[t + 'step'] = sx
      self.L[t + 'pos'] = torch.round(pos / sx)
      self.L[t + 'scale'] = torch.round(fs / sx * 32768).clamp(max=32767)
      d = sat(sat(mul15(d, self.L[t + 'scale']) + self.L[t + 'pos']) + torch.round(E / sx).repeat_interleave(32, 1))
      self.log(f'{t} input {100 * ((d * sx - X).norm() / X.norm()).item():.3f} %')
      for i in range(4):
        d, X = self.attention(f'{t}transformer.layers.{i}.attention', d, X, sx, i == 3)
        d, X = self.mlp(f'{t}transformer.layers.{i}.mlp', d, X, sx, is_last=(i == 3))
    return self.L


class IntPolicy(Big):
  """Big with the integer transformers"""

  def use(self, L):
    self.L = L
    return self

  def temporal(self, side, f, desire, traffic, action_t):
    t = side + '.temporal_summarizer.'
    L, fs = self.L, self.L['feature_step']
    d = torch.round(sat(f / fs)).flatten(1, 2)
    d = L[t + 'mlp2'].run(L[t + 'mlp1'].run(d))
    sx = L[t + 'step']
    E = torch.stack([desire[:, i : i + 25].flatten(1) for i in range(9)], 1)
    E = self.linear(t + 'desire_encoder.net.2', F.silu(self.linear(t + 'desire_encoder.net.0', E)))
    for k, v in (('traffic_encoder', traffic), ('action_t_encoder', action_t)):
      E = E + self.linear(f'{t}{k}.net.2', F.silu(self.linear(f'{t}{k}.net.0', v)))[:, None]
    d = sat(sat(mul15(d, L[t + 'scale']) + L[t + 'pos']) + torch.round(E / sx).repeat_interleave(32, 1)).float()
    for i in range(4):
      d = L[f'{t}transformer.layers.{i}.attention'].run(d, i == 3)
      d = L[f'{t}transformer.layers.{i}.mlp'].run(d)
    return d[:, -1] * sx


def features(m, folder, windows):
  """Outputs of the vision network in floating point. The tensor is cached on disk."""
  path, fs = f'features-{folder}-{windows}.pt', files(folder)
  if not os.path.exists(path):
    out = []
    for i in range(0, len(fs), 24):
      s = sequences(fs[i : i + 24], windows)
      out.append(torch.cat([m.vision(x) for x in s.flatten(0, 1).split(36)]).reshape(len(s), 9, 32, 512).cpu())
    torch.save(torch.cat(out), path)
  return torch.load(path).to(m.d)


def compare(title, y, Y):
  e = y - Y
  print(
    f'{title}: outputs {100 * e.norm() / Y.norm():.3f} %  lat max {e[:, 2062].abs().max():.4f} rms {e[:, 2062].pow(2).mean().sqrt():.4f} acc rms {e[:, 2063].pow(2).mean().sqrt():.4f} | '
    + ' '.join(f'{k[:9]}:{100 * (e[:, a:b].norm() / Y[:, a:b].norm()):.2f}' for k, (a, b) in SLICES.items()),
    flush=True,
  )


def outputs(m, f, controls):
  return torch.cat([m.policy(*b) for b in zip(f.split(32), *(x.split(32) for x in controls))])


def main():
  with torch.no_grad():
    m = Big(device=sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    f_peaks = features(m, 'calibration', 4).cpu()
    f, t = features(m, 'calibration', 1), features(m, 'test', 2)
    m.filters.clear()
    torch.cuda.empty_cache()
    L = PolicyBuilder(m).build(f, *mixed_controls(len(f), m.d), f_peaks=f_peaks)
    torch.save(L, 'policy.pt')
    c = mixed_controls(len(t), m.d, 1)
    p = IntPolicy.__new__(IntPolicy)
    p.__dict__ = dict(m.__dict__)
    compare('test images', outputs(p.use(L), t, c), outputs(m, t, c))


if __name__ == '__main__':
  import policy  # the classes in policy.pt need the name of this module

  policy.main()
