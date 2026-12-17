"""The files of export_images.py: calibration/*.npz, and test/*.npz from other drives"""

import glob
import os

import numpy as np
import torch


def files(folder):
  return sorted(glob.glob(folder + '/*.npz'))


def pairs(planes):
  """(n, 10, 2, 6, 128, 256) frames to (n, 9, 24, 128, 256): for each token time, 2 cameras x {four frames ago, now} x 6 planes"""
  return np.stack([planes[:, :-1], planes[:, 1:]], 3).reshape(len(planes), 9, 24, 128, 256)


def images(paths, tokens=(8,)):
  return torch.from_numpy(np.concatenate([pairs(np.load(p)['planes'])[:, list(tokens)].reshape(-1, 24, 128, 256) for p in paths]))


def sequences(paths, windows=4):
  return torch.from_numpy(np.concatenate([pairs(np.load(p)['planes'])[:windows] for p in paths]))


def calibration_images(count):
  """One or more images from each calibration drive. The last ones come from other drives than the first ones. The array is cached on disk."""
  path = f'calibration-images-{count}.npy'
  if not os.path.exists(path):
    paths, rng, out = files('calibration'), np.random.default_rng(0), np.empty((count, 24, 128, 256), np.uint8)
    order = rng.permutation(len(paths))
    for k in range(count):
      planes, turn = np.load(paths[order[k % len(paths)]])['planes'], k // len(paths)
      i, j = turn % len(planes), (8 - 3 * (turn // len(planes))) % 9
      out[k] = np.stack([planes[i, j], planes[i, j + 1]], 1).reshape(24, 128, 256)
    np.save(path, out[np.argsort(np.arange(count) % len(paths), kind='stable')])
  return torch.from_numpy(np.load(path))


def controls(n, device):
  """No desire, right-hand traffic, usual delays"""
  return torch.zeros(n, 33, 8, device=device), torch.tensor([[1.0, 0.0]], device=device).repeat(n, 1), torch.tensor([[0.3, 0.5]], device=device).repeat(n, 1)


def mixed_controls(n, device, seed=0):
  """Mostly empty desires, some lane changes and turns; both traffic sides; usual delays"""
  g, desire, traffic = torch.Generator().manual_seed(seed), torch.zeros(n, 33, 8), torch.tensor([[1.0, 0.0]]).repeat(n, 1)
  for i in range(0, n, 3):
    desire[i, int(torch.randint(33, (1,), generator=g)), int(torch.randint(1, 8, (1,), generator=g))] = 1
  traffic[::10] = torch.tensor([0.0, 1.0])
  return desire.to(device), traffic.to(device), (torch.rand(n, 2, generator=g) * 0.5 + 0.1).to(device)
