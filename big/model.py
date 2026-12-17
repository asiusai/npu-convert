"""The big driving model in PyTorch, batched and in single precision. `linear(name, x)` runs every matrix product, so that experiments can replace it."""

import torch, torch.nn.functional as F

BLOCKS = [(s, b) for s, c in enumerate((3, 3, 27, 3)) for b in range(c)]
SLICES = dict(
  lane_lines=(0, 528),
  lane_lines_prob=(528, 536),
  road_edges=(536, 800),
  meta=(800, 855),
  desire_pred=(855, 887),
  pose=(887, 899),
  wide_from_device_euler=(899, 905),
  road_transform=(905, 917),
  plan=(917, 1907),
  lead=(1907, 2051),
  lead_prob=(2051, 2054),
  desire_state=(2054, 2062),
  action=(2062, 2066),
)


class Big:
  def __init__(self, path='weights.pt', device='cuda:0', dtype=torch.float32):
    w = torch.load(path, map_location='cpu')
    self.d = device
    self.filters = {}
    self.w = {k: v.to(device, dtype) for k, v in w.items() if k != 'val_548'}
    e = 'vision.encoder.'
    # every convolution without overlap is a matrix product on the pixels of a patch
    for n in [e + 'stem.0'] + [f'{e}stages.{s}.downsample.1' for s in (1, 2, 3)] + [e + 'head.fc']:
      a = self.w[n + '.weight']
      self.w[n + '.weight'] = a.reshape(a.shape[0], -1)  # (out, channel * k * k), channel first

  def linear(self, name, x):
    return self.product(x, self.w[name + '.weight'], self.w.get(name + '.bias'))

  @staticmethod
  def product(x, w, bias=None):  # two dimensions: six times faster than F.linear on this GPU
    y = x.reshape(-1, x.shape[-1]) @ w.T.contiguous()
    return (y if bias is None else y + bias).reshape(*x.shape[:-1], -1)

  def norm(self, name, x):
    w = self.w[name + '.weight']
    return F.layer_norm(x, w.shape, w, self.w[name + '.bias'], 1e-5)

  def depthwise(self, name, x):  # (n, h, w, c)
    """The GPU is slow at depthwise filters. For the small images, use a (sites x sites) matrix per channel."""
    w, (n, h, v, c) = self.w[name + '.weight'], x.shape
    if h * v > 512:
      return F.conv2d(x.permute(0, 3, 1, 2), w, self.w[name + '.bias'], padding=3, groups=c).permute(0, 2, 3, 1)
    key = (name, id(w))
    if key not in self.filters:
      for k in [k for k in self.filters if k[0] == name]:
        del self.filters[k]
      full = torch.zeros(c, h, v, h + 6, v + 6, device=x.device, dtype=w.dtype)
      for i in range(h):
        for j in range(v):
          full[:, i, j, i : i + 7, j : j + 7] = w[:, 0]
      self.filters[key] = full[:, :, :, 3:-3, 3:-3].reshape(c, h * v, h * v).contiguous()
    return torch.bmm(self.filters[key], x.reshape(n, h * v, c).permute(2, 1, 0)).permute(2, 1, 0).reshape(n, h, v, c) + self.w[name + '.bias']

  def gelu(self, name, x):
    return F.gelu(x)

  @staticmethod
  def patches(x, k):  # (n, h, w, c) -> (n, h/k, w/k, c*k*k)
    n, h, w, c = x.shape
    return x.reshape(n, h // k, k, w // k, k, c).permute(0, 1, 3, 5, 2, 4).reshape(n, h // k, w // k, c * k * k)

  def done(self, name, x):
    return x

  def vision(self, img):  # (n, 24, 128, 256) bytes: 2 cameras x {old, new} x 6 planes
    e = 'vision.encoder.'
    x = (img.to(self.d).to(self.w[e + 'stem.0.weight'].dtype) - 127.5) / 63.75
    x = self.norm(e + 'stem.1', self.linear(e + 'stem.0', self.patches(x.permute(0, 2, 3, 1), 4)))
    for s, b in BLOCKS:
      if b == 0 and s:
        x = self.linear(f'{e}stages.{s}.downsample.1', self.patches(self.norm(f'{e}stages.{s}.downsample.0', x), 2))
      n = f'{e}stages.{s}.blocks.{b}.'
      y = self.norm(n + 'norm', self.depthwise(n + 'conv_dw', x))
      y = self.linear(n + 'mlp.fc2', self.gelu(n, self.linear(n + 'mlp.fc1', y)))
      x = self.done(f's{s}.b{b}', x + y * self.w[n + 'gamma'].reshape(-1))
    return self.linear(e + 'head.fc', self.norm(e + 'head.norm', x)).flatten(1, 2)  # (n, 32, 512)

  def mlp(self, name, x):
    return x + self.linear(name + '.c_proj', F.gelu(self.linear(name + '.c_fc', self.norm(name + '.norm', x)), approximate='tanh'))

  def attention(self, name, x, last):
    n, t, _ = x.shape
    q, k, v = self.linear(name + '.c_attn', self.norm(name + '.norm', x)).reshape(n, t, 3, 8, 64).permute(2, 0, 3, 1, 4)
    q, k = self.norm(name + '.q_norm', q), self.norm(name + '.k_norm', k)
    # F.scaled_dot_product_attention gives wrong results on this GPU for tensors that are not contiguous.
    if last:
      y, x = (q[:, :, -1:] @ k.transpose(-1, -2) * 0.125).softmax(-1) @ v, x[:, -1:]
    else:
      y = (q @ k.transpose(-1, -2) * 0.125).masked_fill(~torch.ones(t, t, dtype=torch.bool, device=x.device).tril(), -torch.inf).softmax(-1) @ v
    return x + self.linear(name + '.c_proj', y.transpose(1, 2).flatten(2))

  def summary(self, side, f):  # (..., 512): depends on one frame only
    return self.mlp(side + '.temporal_summarizer.mlp2', self.mlp(side + '.temporal_summarizer.mlp1', f))

  def temporal(self, side, f, desire, traffic, action_t):
    t = side + '.temporal_summarizer.'
    x = self.summary(side, f) + self.w[t + 'pos'] + self.w[t + 'spatial_pos_embedding.weight']  # (n, 9, 32, 512)
    d = torch.stack([desire[:, i : i + 25].flatten(1) for i in range(9)], 1)
    x = x + self.linear(t + 'desire_encoder.net.2', F.silu(self.linear(t + 'desire_encoder.net.0', d)))[:, :, None]
    for n, v in (('traffic_encoder', traffic), ('action_t_encoder', action_t)):
      x = x + self.linear(f'{t}{n}.net.2', F.silu(self.linear(f'{t}{n}.net.0', v)))[:, None, None]
    x = x.flatten(1, 2)
    for i in range(4):
      x = self.attention(f'{t}transformer.layers.{i}.attention', x, i == 3)
      x = self.mlp(f'{t}transformer.layers.{i}.mlp', x)
    return x[:, -1]

  def policy(self, f, desire, traffic, action_t):  # (n, 9, 32, 512), (n, 33, 8), (n, 2), (n, 2)
    p, h, o = 'point_policy.', 'off_policy.temporal_hydra.', {}
    x = self.mlp(p + 'summarizer.mlp2', self.mlp(p + 'summarizer.mlp1', f[:, -1].mean(1)))
    for n in ('lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'road_transform', 'wide_from_device_euler'):
      o[n] = self.linear(f'{p}hydra.final_layer.{n}', x)
    o['pose'] = self.linear(p + 'hydra.final_layer.pose', self.mlp(p + 'hydra.head_mlp.pose', x)) * self.w[p + 'hydra.scale_layer.pose.scale']
    s = self.temporal('off_policy', f, desire, traffic, action_t)
    for n in ('plan', 'lead', 'lead_prob', 'desire_state'):
      o[n] = self.linear(f'{h}final_layer.{n}', self.mlp(f'{h}head_mlp.{n}', s))
      if n in ('plan', 'lead'):
        o[n] = o[n] * self.w[f'{h}scale_layer.{n}.scale']
    s = self.temporal('on_policy', f, desire, traffic, action_t)
    h = 'on_policy.temporal_hydra.'
    o['action'] = self.linear(h + 'final_layer.action', self.mlp(h + 'head_mlp.action', s)) * self.w[h + 'scale_layer.action.scale']
    return torch.cat([o[n] for n in SLICES], 1)
