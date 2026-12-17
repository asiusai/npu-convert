"""The integer arithmetic of the DSP for the vision network of the big model, and the builders of its layers.
All stored tensors are 16-bit. Here they are signed codes d (the DSP stores d + 32768 for the matrix engine)."""

import torch, math
import torch.nn.functional as F
from model import BLOCKS, Big

EXACT = False  # True: double precision, the same bits as the DSP


def wide(x):
  return x.double() if EXACT else x.float()


def sat(x):
  return x.clamp(-32768, 32767)


def mul15(a, b):
  return sat(torch.floor((wide(a) * b * 2 + 32768) / 65536))  # vmpy(Vh,Vh):<<1:rnd:sat


# ***** matrix engine *****
def gptq(K, H, scale, lo=-128, hi=127, damp=1e-3, block=256):
  """Integers Q with K ~ Q * scale[:, None]. H: covariance of the inputs in the same units. Minimizes (K - Q scale) H (K - Q scale)^T row by row."""
  n = K.shape[1]
  d = H.diag()
  order = (d / d.max() + 1).argsort(descending=True)
  inv = order.argsort()
  W = K[:, order].clone()
  H = H[order][:, order].double().cpu()
  H.diagonal().add_(damp * d.mean().double().cpu() + 1e-12)  # on the CPU: PyTorch for the 7900 XTX crashes here
  U = torch.linalg.cholesky(torch.cholesky_inverse(torch.linalg.cholesky(H)), upper=True).float().to(K.device)
  Q = torch.zeros_like(W)
  s = scale
  for a in range(0, n, block):
    b = min(n, a + block)
    w, u = W[:, a:b], U[a:b, a:b]
    E = torch.zeros_like(w)
    for i in range(b - a):
      q = (w[:, i] / s).round().clamp(lo, hi)
      Q[:, a + i] = q
      e = (w[:, i] - q * s) / u[i, i]
      E[:, i] = e
      if i + 1 < b - a:
        w[:, i + 1 :] -= e[:, None] * u[i, i + 1 :][None]
    if b < n:
      W[:, b:] -= E @ U[a:b, b:]
  return Q[:, inv]


def up(value):
  """Round a positive multiplier up to 2^e * (1 + m/1024)."""
  e = torch.floor(torch.log2(value))
  m = torch.ceil((value / 2.0**e - 1) * 1024 - 1e-6)
  return 2.0**e * (1 + m / 1024)


def split(S):
  """Multiplier (output codes per unit of sum) to the fields e and m: S = 2^(e-24) (1 + m/1024)"""
  e = torch.floor(torch.log2(S * (1 + 1e-7)))
  m = torch.round((S / 2.0**e - 1) * 1024)
  return e + 24, m


class Double:
  """16-bit weights in two passes: high bytes, and low bytes as a correction around the code `center`"""

  def run(self, d):
    shape = d.shape[:-1]
    x = wide(d.reshape(-1, d.shape[-1]))
    y = 0
    for q, b, e in ((self.hi, self.bh, self.e), (self.lo, self.bl, self.e - 8)):
      t = torch.floor(x @ wide(q).T.contiguous() / 256) + wide(b)
      y = y + torch.floor(torch.floor(t * 2.0 ** (wide(e) - 8)) * (1024 + wide(self.m)) / 2.0**18).clamp(0, 65535)
    return (y.clamp(0, 65535) - 32768).float().reshape(*shape, -1)


def double(K, bias, step_out, mean, zero_out, H):
  m = Double()
  step_out = torch.as_tensor(step_out, device=K.device, dtype=torch.float32).expand(K.shape[0])
  S = up((K.abs().amax(1).clamp(min=1e-20) / 127.0 / step_out).double()).clamp(min=2.0**-15)
  r = (S * step_out).float()  # the low pass needs e >= 0: S >= 2^-16
  q = torch.round(K / r[:, None] * 256)
  m.hi = torch.floor((q + 128) / 256).clamp(-128, 127)
  m.lo = (q - 256 * m.hi).clamp(-128, 127)
  bias = bias + ((K - q / 256 * r[:, None]) @ mean)
  m.S, m.step = S.float(), step_out
  m.e, m.m = split(S)
  # The high pass cannot go below 0: results below the center are lost. The low pass has its mean at the center, and room for ten standard deviations.
  room = (10 * ((m.lo @ H) * m.lo).sum(1).clamp(min=0).sqrt()).double() * S / 256 + 16
  center = torch.minimum(room.clamp(max=8192.0), S * 2.0**29)
  total = bias.double() / step_out + 32768 + zero_out
  constant = (m.lo.double() @ mean.double()) * S / 256  # of the low pass. The high pass takes it
  m.bh = torch.round((total - center + constant) / (S * 256))
  m.bl = torch.round((total - m.bh * S * 256 + 1.0) / S + 0.5)
  return m


class Matrix:
  """q: (out, in) int8 values. S: output codes per unit of sum. 16-bit weights have twice the inputs: the codes, then the codes / 256."""

  def run(self, d):
    if self.wide:
      d = torch.cat([d, torch.floor((d + 128) / 256)], -1)
    shape = d.shape[:-1]
    D = wide(d.reshape(-1, d.shape[-1])) @ wide(self.q).T.contiguous()
    t = torch.floor(D / 256) + wide(self.b)
    y = torch.floor(torch.floor(t * 2.0 ** (wide(self.e) - 8)) * (1024 + wide(self.m)) / 2.0**18)
    return (y.clamp(0, 65535) - 32768).float().reshape(*shape, -1)


SCALES = tuple(round(1.0 - 0.03 * i, 3) for i in range(19))


def nearest_dsp_scale(value):
  """Round a positive multiplier to the nearest representable DSP scale 2^e * (1 + m/1024)."""
  v = value.clamp(min=2.0**-22)
  e = torch.floor(torch.log2(v))
  m = torch.round((v / 2.0**e - 1) * 1024)
  e = torch.where(m == 1024, e + 1, e)
  m = torch.where(m == 1024, torch.zeros_like(m), m)
  return 2.0**e * (1 + m / 1024)


def cd_refine(K, H, Q, scale, lo=-128, hi=127, iters=5):
  """Cyclic coordinate descent on int8 weights Q minimizing (K - Q scale) H (K - Q scale)^T."""
  n = K.shape[1]
  inv_ds = (1.0 / H.diag().clamp(min=1e-12))[None, :] / scale[:, None]
  R = (K - Q * scale[:, None]) @ H
  for _ in range(iters):
    for j in range(n):
      q_old = Q[:, j]
      q_new = (q_old + R[:, j] * inv_ds[:, j]).round().clamp(lo, hi)
      dq = q_new - q_old
      Q[:, j] = q_new
      R.addr_(dq * scale, H[j], alpha=-1.0)
  return Q


def rounded(K, H, tries, damp=1e-3):
  """8-bit weights and the scale of each row. Some rows have a few large weights: a smaller scale cuts them off, but rounds the others better.
  The rows are independent: try all scales together."""
  Q = gptq(K.repeat(len(tries), 1), H, torch.cat(tries), damp=damp).reshape(len(tries), *K.shape)
  best = torch.stack([(((K - q * r[:, None]) @ H) * (K - q * r[:, None])).sum(1) for q, r in zip(Q, tries)]).argmin(0)
  rows = torch.arange(len(K), device=K.device)
  return Q[best, rows], torch.stack(tries)[best, rows]


def matrix(K, bias, step_out, H, mean, bits16=False, zero_out=0.0):
  """K: value per input code. bias: value. step_out: value per output code. H, mean: covariance and mean of the input codes. zero_out: signed output code of the value 0."""
  m = Matrix()
  m.wide = bits16
  step_out = torch.as_tensor(step_out, device=K.device, dtype=torch.float32).expand(K.shape[0])
  S = up((K.abs().amax(1).clamp(min=1e-20) / (127.49 if not bits16 else 127.0) / step_out).double()).clamp(min=2.0**-22)
  r = (S * step_out).float()
  if bits16:
    q = torch.round(K / r[:, None] * 256)
    hi = torch.floor((q + 128) / 256).clamp(-128, 127)
    m.q = torch.cat([hi, (q - 256 * hi).clamp(-128, 127)], 1)
    eff = q / 256
  else:
    q, r = rounded(K, H, [(up(S * c).clamp(min=2.0**-22) * step_out).float() for c in SCALES])
    for _ in range(2):
      Hq = q @ H
      r_opt = ((K * Hq).sum(1) / (q * Hq).sum(1).clamp(min=1e-20)).clamp(min=1e-12)
      r2 = (nearest_dsp_scale(r_opt.double() / step_out) * step_out).float()
      q2 = gptq(K, H, r2)
      e1 = (((K - q * r[:, None]) @ H) * (K - q * r[:, None])).sum(1)
      e2 = (((K - q2 * r2[:, None]) @ H) * (K - q2 * r2[:, None])).sum(1)
      better = e2 < e1
      q = torch.where(better[:, None], q2, q)
      r = torch.where(better, r2, r)
    m.q, S, eff = q, (r.double() / step_out), q
  bias = bias + ((K - eff * r[:, None]) @ mean)
  m.S, m.step = S.float(), step_out
  m.e, m.m = split(S)
  unit = S * 256  # output codes per unit of t
  m.b = torch.round((bias.double() / step_out + 32768 + zero_out + 0.5) / unit + 0.5)  # the two floors
  return m


# ***** vector units *****
class Depthwise:
  def run(self, d, h, w):
    """(n, sites, c) signed codes"""
    n, _, c = d.shape
    x = F.pad(d.reshape(n, h, w, c).permute(0, 3, 1, 2), (3, 3, 3, 3))
    q = self.q[:, None]
    y = F.conv2d(wide(x), wide(q), groups=c) if h * w > 512 or EXACT else self.fast(d, h, w).permute(0, 2, 1).reshape(n, c, h, w)
    return sat(torch.floor((y + wide(self.bias)[None, :, None, None]) / 2.0 ** wide(self.shift)[None, :, None, None])).flatten(2).permute(0, 2, 1).float()

  def fast(self, d, h, w):
    if getattr(self, 'full', None) is None:
      c = len(self.q)
      full = torch.zeros(c, h, w, h + 6, w + 6, device=d.device)
      for i in range(h):
        for j in range(w):
          full[:, i, j, i : i + 7, j : j + 7] = self.q
      self.full = full[:, :, :, 3:-3, 3:-3].reshape(c, h * w, h * w).contiguous()
    return torch.bmm(self.full, d.permute(2, 1, 0).contiguous()).permute(2, 1, 0)


def depthwise(w, bias, step_in, step_out):
  """w: (c, 1, 7, 7)"""
  m = Depthwise()
  k = w[:, 0] * (step_in / step_out)[:, None, None]
  peak, total = k.abs().amax((1, 2)).clamp(min=1e-9), k.abs().sum((1, 2)).clamp(min=1e-9)
  m.shift = torch.floor(torch.log2(torch.minimum(32767 / peak, 65000 / total))).clamp(max=24)
  s = 2.0**m.shift
  m.q = torch.round(k * s[:, None, None])
  m.bias = torch.round((bias / step_out + 0.5) * s)
  m.step = step_out
  m.full = None
  return m


def root(x):
  """1 / sqrt(x) with ordinary single-precision operations"""
  y = (0x5F375A86 - (x.contiguous().view(torch.int32) >> 1)).view(torch.float32)
  h = 0.5 * x
  for _ in range(2):
    y = y * (1.5 - h * (y * y))
  return y


def statistic_weights(step):
  """Weights of the channels in the sums of a norm, and the value of one unit. They are as large as the 32-bit sum of squares allows, also when all codes are at their limit."""
  f = step / step.max()
  size = min(32767.0, (2.0**31 * 0.98 / f.pow(2).sum().item()) ** 0.5)
  return torch.round(f * size), 32768 * step.max() / size


class Norm:
  """out = (d * G + M * I) >> R per site, with G and M from the statistics of the site. The output code is ((x - mean) / sd + center) / (tau * step)."""

  def gains(self, d):
    r = mul15(d, self.f)
    inv = 1.0 / d.shape[-1]  # single precision in the order of the DSP program
    mean, var = wide(r).sum(-1).float() * inv, (wide(r) * wide(r)).sum(-1).float() * inv
    var = var - mean * mean
    y = root(var + self.eps)
    return torch.round(y * self.kg).clamp(-32767, 32767), torch.round((self.center - mean * y) * self.km).clamp(-32767, 32767)

  def run(self, d):
    G, M = self.gains(d)
    return sat(torch.floor((wide(d) * G[..., None] + wide(M)[..., None] * self.I + 2.0 ** (self.R - 1)) / 2.0**self.R)).float()

  def bias(self, W, g, beta):
    """What the next matrix W must add for the weights and biases of this norm"""
    return W @ (beta - g * self.center)


def norm(step, tau, inv, high, low):
  """inv: largest 1 / sd of a site. high, low: largest mean / sd and -mean / sd"""
  m = Norm()
  m.step, m.tau = step, tau
  m.R = R = min(15, math.floor(math.log2(32767 / ((inv / tau).item() * 1.25))))
  m.center = ((high - low) / 2).float()  # the next matrix removes it
  reach = 2.0**R * ((high + low) / 2 * 1.5 + 0.005).item() / (tau * step.min()).item()  # the largest product M * I. Both get the same number of bits
  span = min(32767.0, max(math.sqrt(reach), reach / 32767))
  m.I = torch.round(step.min() / step * span)
  m.f, u = statistic_weights(step)
  m.eps = (1e-5 / u**2).float()
  m.kg = (2.0**R / (tau * u)).float()
  m.km = (2.0**R / (tau * step.min()) / span).float()
  return m


GELU_H = lambda u: u * 0.5 * torch.erfc(u / 2**0.5)


def gelu_tanh_h(u):
  return u * 0.5 * (1 - torch.tanh((2 / math.pi) ** 0.5 * (u + 0.044715 * u**3)))


def gelu_table(h):
  """64 segments of h(u) on 0..4, value 2^-17 per code: base and slope (per segment), best line in each segment"""
  t = torch.linspace(0, 1, 65, dtype=torch.float64)
  A = torch.stack([torch.ones(65, dtype=torch.float64), t], 1)
  c = []
  for s in range(64):
    c.append(torch.linalg.lstsq(A, (h((s + t) / 16) * 2**17)[:, None]).solution[:, 0])
  return torch.round(torch.stack(c, 1)).float()


class Gelu:
  """Input 2^-p per code, the same in a tile of 32 channels. Output `step` per code for each channel. gelu(x) = max(x, 0) - h(|x|). Signed output code of 0: zero."""

  def run(self, d):
    a = torch.minimum(d.abs(), self.limit) * 2.0**self.shift
    i = torch.floor(a / 512)
    f = (a - 512 * i) * 64
    T = self.table
    v = T[0][i.long()] + mul15(T[1][i.long()], f).float()
    return (mul15(d.clamp(min=0) - mul15(v, self.size), self.scale) + self.zero).float()


def gelu(p, step, h=GELU_H):
  """step: wanted value per output code, at least 2^-p"""
  m = Gelu()
  m.p, m.shift = p, 13 - p
  m.limit = torch.floor(32767 / 2.0**m.shift)
  m.table = gelu_table(h).to(p.device)
  m.size = 2.0 ** (p - 2)  # the table has 2^-17 per code
  m.scale = torch.round(2.0**-p / step * 32768).clamp(1, 32767)
  m.step = 2.0**-p * 32768 / m.scale
  m.zero = torch.ceil(0.1701 / m.step) + 1 - 32768
  return m


def best_steps(A, e, low, high, start, noise=0.0, rounds=400):
  """Steps of the inputs of a matrix with 8-bit weights, so that its output error is small. A: size of the weights. e: variance of the inputs.
  The largest weight of a row, in steps, gives the rounding of all its weights: sum_i max_j (A_ij s_j)^2 * sum_j e_j / s_j^2. noise: weight of the rounding of the inputs"""
  exact = lambda s: ((A * s).amax(1).pow(2).mean() * (e / s**2).sum() + noise * (A * s).pow(2).sum(1).mean()).item()
  with torch.enable_grad():
    u = start.clamp(min=low, max=high).log().requires_grad_()
    best, keep = exact(u.detach().exp()), u.detach().clone()
    opt = torch.optim.Adam([u], lr=0.03)
    for i in range(rounds):
      s = u.exp()
      B = A * s
      top = B.detach().amax(1)
      smooth = (B / top[:, None]).pow(24).sum(1).pow(1 / 24) * top
      loss = (smooth.pow(2).mean() * (e / s**2).sum() + noise * B.pow(2).sum(1).mean()).log()
      opt.zero_grad()
      loss.backward()
      opt.param_groups[0]['lr'] = 0.03 * (1 - i / rounds) + 0.001
      opt.step()
      with torch.no_grad():
        u.copy_(torch.minimum(torch.maximum(u, low.log()), high.log()))
        if (now := exact(u.exp())) < best:
          best, keep = now, u.detach().clone()
  return keep.exp()


# ***** vision network *****
def run(L, img, d, tap=lambda name, x: None):
  """Features of images with the integer network"""
  px = Big.patches(img.to(d).float().permute(0, 2, 3, 1), 4).flatten(1, 2)
  N = L['stem.1'].run(L['stem.0'].run(px * 256 - 32768))
  (a, b), _ = L['stem.x']
  D = sat(mul15(N, a) + b).float()
  tap('stem', D)
  h, w = 32, 64
  for s, i in BLOCKS:
    if i == 0 and s:
      nm = L[f'stages.{s}.downsample.0']
      N = nm.run(D)
      D = L[f'stages.{s}.downsample.1'].run(Big.patches(N.reshape(-1, h, w, N.shape[-1]), 2).flatten(1, 2))
      h, w = h // 2, w // 2
      tap(f'down{s}', D)
    n = f'stages.{s}.blocks.{i}.'
    Z = L[n + 'conv_dw'].run(D, h, w)
    tap(n + 'z', Z)
    N = L[n + 'norm'].run(Z)
    tap(n + 'n', N)
    H = L[n + 'gelu'].run(L[n + 'mlp.fc1'].run(N))
    tap(n + 'h', H)
    D = sat(D + L[n + 'mlp.fc2'].run(H))
    tap(n + 'x', D)
  y = L['head.fc'].run(L['head.norm'].run(D))
  tap('features', y)
  return y * L['feature_step']
