"""Camera planes of recorded segments for the NPU conversions, as modeld makes them. Run it on a PC, in openpilot's Python environment.

export_images.py windows FOLDER SEGMENT...     four windows of ten frames per segment, 0.2 s apart: FOLDER/SEGMENT.npz, (4, 10, 2, 6, 128, 256).
                                               For calibrate.py and big/convert
export_images.py drive FOLDER SEGMENT...       --frames frames in a row, with the other inputs of each frame: FOLDER/SEGMENT.npz.
                                               For quantize_policy.py and the tests
export_images.py monitoring FOLDER SEGMENT...  --frames driver images of each segment: FOLDER/monitoring-SEGMENT.npy. For calibrate.py

A segment is a folder with fcamera, ecamera (dcamera for monitoring) and its log. The images get the camera calibration of the drive, as in the car.
--uncalibrated gives the images of a device before its first calibration instead (SEGMENT-uncalibrated): the models must work on them too.
"""

import argparse
import json
import multiprocessing
import random
import struct
import subprocess
import zlib
from pathlib import Path

import numpy as np
from openpilot.common.transformations.camera import _os_config, _os_fisheye
from openpilot.common.transformations.model import DM_INPUT_SIZE, dmonitoringmodel_intrinsics, get_warp_matrix
from openpilot.selfdrive.npu.hexagon_model import CameraSampler
from openpilot.system.camerad.cameras.nv12_info import get_nv12_info

WIDTH, HEIGHT = _os_fisheye.width, _os_fisheye.height
MONITORING_TRANSFORM = np.linalg.inv(np.dot(dmonitoringmodel_intrinsics, np.linalg.inv(_os_fisheye.intrinsics))).astype(np.float32)
RPY = np.array([0., .03, 0.], np.float32)  # typical calibration for a segment without a log
WINDOWS, FRAMES, STEP = 4, 10, 4
FIRST = 300  # of a drive: the car moves


def video(segment, letter):
  return next((p for p in (segment / f'{letter}camera.mp4', segment / f'{letter}camera.hevc') if p.exists()), None)


def frames(path, wanted):
  """{number: camera frame} with the memory layout of camerad"""
  stride, y_height, uv_height, size = get_nv12_info(WIDTH, HEIGHT)
  raw, found = WIDTH * HEIGHT * 3 // 2, {}
  command = ['ffmpeg', '-v', 'quiet', '-nostdin', '-i', str(path), '-vsync', '0', '-frames:v', str(max(wanted) + 1), '-pix_fmt', 'nv12', '-f', 'rawvideo', '-']
  with subprocess.Popen(command, stdout=subprocess.PIPE, bufsize=raw) as process:
    for i in range(max(wanted) + 1):
      if len(data := process.stdout.read(raw)) < raw:
        break
      if i in wanted:
        image, found[i] = np.frombuffer(data, np.uint8).reshape(-1, WIDTH), np.zeros(size, np.uint8)
        lines = found[i][: stride * (y_height + uv_height)].reshape(-1, stride)
        lines[:HEIGHT, :WIDTH], lines[y_height : y_height + HEIGHT // 2, :WIDTH] = image[:HEIGHT], image[HEIGHT:]
  return found


def log_calibration(segment):
  """First extrinsicsCalibration in the segment log, as modeld gets it in the car."""
  import zstandard
  from openpilot.cereal import log
  path = next((segment / n for n in ('rlog.zst', 'qlog.zst') if (segment / n).is_file()), None)
  try:
    for m in log.Event.read_multiple_bytes(zstandard.ZstdDecompressor().decompressobj().decompress(path.read_bytes())) if path else ():
      if m.which() == 'extrinsicsCalibration' and len(m.extrinsicsCalibration.rpyCalib) == 3:
        rpy = np.array(m.extrinsicsCalibration.rpyCalib, np.float32)
        return rpy if 0 < np.abs(rpy).max() < .2 else RPY
  except Exception:
    pass
  return RPY


def calibration(segment):
  """The calibration of the drive: from the localizer file of comma5k, or from the log"""
  if not (localizer := segment / 'localizer.safetensors').exists():
    return log_calibration(segment)
  data = localizer.read_bytes()
  start = 8 + struct.unpack('<Q', data[:8])[0]
  first, last = json.loads(data[8:start])['rpy']['data_offsets']
  rpy = np.frombuffer(data[start + first : start + last], np.float64).astype(np.float32)
  return rpy if 0 < np.abs(rpy).max() < 0.2 else RPY


def monitoring_planes(frame):
  """Scaled driver image as the 16 input planes of the first layer (pixels of each 4 x 4 block)."""
  m, (width, height), stride = MONITORING_TRANSFORM, DM_INPUT_SIZE, get_nv12_info(WIDTH, HEIGHT)[0]
  columns, rows = (np.rint(m[i, i] * np.arange(size, dtype=np.float32) + m[i, 2]).astype(int) for i, size in enumerate(DM_INPUT_SIZE))
  luma = frame[:HEIGHT * stride].reshape(HEIGHT, stride)
  image = np.where((rows < HEIGHT)[:, None], luma[np.minimum(rows, HEIGHT - 1)[:, None], columns], 16).astype(np.uint8)
  return image.reshape(height // 4, 4, width // 4, 4).transpose(1, 3, 0, 2).reshape(16, height // 4, width // 4)


def planes(segment, numbers, uncalibrated):
  """(frames, 2 cameras, 6, 128, 256), or None when a frame is missing"""
  out, rpy = np.zeros((len(numbers), 2, 6, 128, 256), np.uint8), np.zeros(3, np.float32) if uncalibrated else calibration(segment)
  for c, (letter, camera) in enumerate((('f', _os_config.narrow_road), ('e', _os_config.wide_road))):
    if (path := video(segment, letter)) is None:
      return None
    found, sampler = frames(path, set(numbers)), CameraSampler(WIDTH, HEIGHT)
    transform = get_warp_matrix(rpy, camera.intrinsics, c == 1).astype(np.float32)
    for i, number in enumerate(numbers):
      if number not in found:
        return None
      sampler.run(found[number], transform, out[i, c])
  return out


def controls(name, frames):
  """The other inputs of a drive: mostly no desire, some lane changes and turns; both traffic sides; different delays. Always the same for a name.
  With constant inputs, a conversion only fits them: 8-bit weights of the desire encoder became zero."""
  rng = np.random.default_rng(zlib.crc32(name.encode()))
  desire = np.zeros((frames, 8), np.float32)
  for t in np.flatnonzero(rng.random(frames) < 1 / 144):  # half of the frames have no desire in their history
    desire[t, rng.integers(1, 8)] = 1
  return dict(desire=desire, traffic_convention=np.array([0, 1] if rng.random() < 0.2 else [1, 0], np.float32), action_t=rng.uniform(0.1, 0.6, 2).astype(np.float32))


def export(job):
  kind, folder, segment, count, uncalibrated = job
  name = segment.name + '-uncalibrated' * uncalibrated
  path = folder / (f'monitoring-{name}.npy' if kind == 'monitoring' else f'{name}.npz')
  if path.exists():
    return segment.name, 'exists'
  if kind == 'monitoring':
    wanted = sorted({int(i) for i in np.linspace(4, 1190, count)})
    found = frames(video(segment, 'd'), set(wanted)) if video(segment, 'd') else {}
    if not found:
      return segment.name, 'has no driver camera'
    np.save(path, np.array([monitoring_planes(found[i]) for i in wanted if i in found]))
    return segment.name, f'{len(found)} images'
  rng = random.Random(segment.name)
  times = [rng.randrange(40 + i * 1150 // WINDOWS, 40 + (i + 1) * 1150 // WINDOWS) for i in range(WINDOWS)]
  numbers = [t - STEP * (FRAMES - 1 - i) for t in times for i in range(FRAMES)] if kind == 'windows' else list(range(FIRST, FIRST + count))
  if (found := planes(segment, numbers, uncalibrated)) is None:
    return segment.name, 'is too short'
  if kind == 'windows':
    np.savez(path, planes=found.reshape(WINDOWS, FRAMES, *found.shape[1:]))
  else:
    np.savez(path, planes=found, **controls(name, count))
  return segment.name, 'done'


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument('kind', choices=('windows', 'drive', 'monitoring'))
  parser.add_argument('folder', type=Path)
  parser.add_argument('segments', nargs='+', type=Path)
  parser.add_argument('--frames', type=int, default=100, help='frames of a drive, or driver images of a segment')
  parser.add_argument('--uncalibrated', action='store_true', help='the calibration angles are zero')
  parser.add_argument('--jobs', type=int, default=8)
  args = parser.parse_args()
  args.folder.mkdir(parents=True, exist_ok=True)
  with multiprocessing.Pool(args.jobs) as pool:
    for name, result in pool.imap_unordered(export, [(args.kind, args.folder, s, args.frames, args.uncalibrated) for s in args.segments]):
      if result != 'done':
        print(name, result, flush=True)
