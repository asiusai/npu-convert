"""8-bit weights for the output networks: writes heads.pt. Their last layers keep 16 bits."""

import sys
import torch
import torch.nn.functional as F
from images import mixed_controls
from model import Big
from policy import compare, features, outputs
from sim import SCALES, best_steps, cd_refine, rounded
from vision import solve


def per_row_ridge_cv(x_in, target_y, W):
  """Per-row cross-validated ridge adjustment D, extra_bias on a 75/25 split."""
  n = len(x_in)
  sp = n * 3 // 4
  mu1 = x_in[:sp].mean(0)
  dx1 = x_in[:sp] - mu1
  e1 = target_y[:sp] - x_in[:sp] @ W.T
  H1 = dx1.T @ dx1 / sp
  C1 = (e1 - e1.mean(0)).T @ dx1 / sp
  dx2 = x_in[sp:] - mu1
  e2 = target_y[sp:] - x_in[sp:] @ W.T
  H2 = dx2.T @ dx2 / (n - sp)
  C2 = (e2 - e2.mean(0)).T @ dx2 / (n - sp)

  damps = (1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 0.3, 1.0, 3.0, 10.0, 30.0)
  scores, valid_damps = [torch.zeros(len(W), device=W.device)], []
  for k in damps:
    try:
      D = solve(C1, H1, k)
    except torch._C._LinAlgError:
      continue
    valid_damps.append(k)
    scores.append(((D @ H2) * D).sum(1) - 2 * (D * C2).sum(1))
  best_idx = torch.stack(scores).argmin(0)

  mu = x_in.mean(0)
  dx = x_in - mu
  e = target_y - x_in @ W.T
  Hall = dx.T @ dx / n
  Call = (e - e.mean(0)).T @ dx / n
  D_all = torch.zeros_like(W)
  for idx, k in enumerate(valid_damps, 1):
    mask = best_idx == idx
    if mask.any():
      D_all[mask] = solve(Call[mask], Hall, k)
  eb = torch.where(best_idx > 0, e.mean(0) - D_all @ mu, torch.zeros(len(W), device=W.device))
  return W + D_all, eb


def quant_linear(W, x_in, target_y, damp=1e-3, cd_rounds=3):
  W, extra_bias = per_row_ridge_cv(x_in, target_y, W)
  one = torch.ones_like(x_in[0])
  s = best_steps(W.abs(), x_in.var(0).clamp(min=1e-12), one / 100, one * 100, one, rounds=600)  # the DSP divides the inputs by them
  s = s / s.max()
  xs = x_in / s
  mu = xs.mean(0)
  H = (xs - mu).T @ (xs - mu) / len(xs)
  Ws = W * s
  r0 = Ws.abs().amax(1).clamp(min=1e-12) / 127
  q, r = rounded(Ws, H, [r0 * c for c in SCALES], damp=damp)
  for _ in range(cd_rounds):
    q = cd_refine(Ws, H, q, r, iters=5)
    Hq = q @ H
    r_opt = ((Ws * Hq).sum(1) / (q * Hq).sum(1).clamp(min=1e-20)).clamp(min=1e-12)
    q2 = cd_refine(Ws, H, q.clone(), r_opt, iters=5)
    e1 = (((Ws - q * r[:, None]) @ H) * (Ws - q * r[:, None])).sum(1)
    e2 = (((Ws - q2 * r_opt[:, None]) @ H) * (Ws - q2 * r_opt[:, None])).sum(1)
    better = e2 < e1
    q = torch.where(better[:, None], q2, q)
    r = torch.where(better, r_opt, r)
  bias = extra_bias - ((q * r[:, None] - Ws) @ mu)
  return q, r, bias, s


def build(m_ref, f_cal_cpu):
  dev = m_ref.d
  full = dict(m_ref.w)
  m = Big.__new__(Big)
  m.__dict__ = dict(m_ref.__dict__)
  m.w = dict(full)
  saved = {}

  def quant_mlp(name, x_q, x_fp):
    n_q = m.norm(name + '.norm', x_q)
    n_fp = m_ref.norm(name + '.norm', x_fp)
    W1 = full[name + '.c_fc.weight']
    B1 = full.get(name + '.c_fc.bias', torch.zeros(len(W1), device=dev))
    t1 = n_fp @ W1.T
    q1, r1, b1, s1 = quant_linear(W1, n_q, t1)
    saved[name + '.c_fc'] = dict(q=q1.cpu(), r=r1.cpu(), bias=b1.cpu(), s=s1.cpu())
    m.w[name + '.c_fc.weight'] = q1 * r1[:, None] / s1
    m.w[name + '.c_fc.bias'] = B1 + b1

    h_q = F.gelu(m.linear(name + '.c_fc', n_q), approximate='tanh')
    h_fp = F.gelu(t1 + B1, approximate='tanh')
    W2 = full[name + '.c_proj.weight']
    B2 = full.get(name + '.c_proj.bias', torch.zeros(len(W2), device=dev))
    t2_delta = (x_fp + h_fp @ W2.T) - x_q
    q2, r2, b2, s2 = quant_linear(W2, h_q, t2_delta)
    saved[name + '.c_proj'] = dict(q=q2.cpu(), r=r2.cpu(), bias=b2.cpu(), s=s2.cpu())
    m.w[name + '.c_proj.weight'] = q2 * r2[:, None] / s2
    m.w[name + '.c_proj.bias'] = B2 + b2
    return x_q + m.linear(name + '.c_proj', h_q), x_fp + h_fp @ W2.T + B2

  x0 = f_cal_cpu.mean(2).reshape(-1, 512)[::2].to(dev)
  xq, xf = quant_mlp('point_policy.summarizer.mlp1', x0, x0)
  xq, xf = quant_mlp('point_policy.summarizer.mlp2', xq, xf)
  quant_mlp('point_policy.hydra.head_mlp.pose', xq, xf)

  cc = mixed_controls(len(f_cal_cpu), dev, seed=0)
  s_off, s_on = [], []
  for b_cpu, *cb in zip(f_cal_cpu.split(32), *(x.split(32) for x in cc)):
    b = b_cpu.to(dev)
    s_off.append(m_ref.temporal('off_policy', b, *cb))
    s_on.append(m_ref.temporal('on_policy', b, *cb))
  s_off, s_on = torch.cat(s_off), torch.cat(s_on)

  for k in ('plan', 'lead', 'lead_prob', 'desire_state'):
    quant_mlp(f'off_policy.temporal_hydra.head_mlp.{k}', s_off, s_off)
  quant_mlp('on_policy.temporal_hydra.head_mlp.action', s_on, s_on)
  return saved, m


if __name__ == '__main__':
  with torch.no_grad():
    m_ref = Big(device=sys.argv[1] if len(sys.argv) > 1 else 'cuda:0')
    f_cpu = features(m_ref, 'calibration', 4).cpu()
    t = features(m_ref, 'test', 2)
    m_ref.filters.clear()
    torch.cuda.empty_cache()
    saved, m = build(m_ref, f_cpu)
    torch.save(saved, 'heads.pt')
    c = mixed_controls(len(t), m_ref.d, 1)
    compare('test images', outputs(m, t, c), outputs(m_ref, t, c))
