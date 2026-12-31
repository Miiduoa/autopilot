"""Offline CPU inference on fixed byte ranges of KITTI tracking image_2. No access to annotations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from importlib import import_module
import io
from pathlib import Path
import re
import struct
from unittest.mock import patch
import zlib

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import MODEL_SHA, detect, detect_windows, verified


FRCNN_SHA = "fb6a3cc702b1df54c18a44b26708cd083614211062d0c36d2ca7bf9270df3533"


@dataclass(frozen=True)
class Sample:
  start: int
  end: int  # inclusive
  digest: str
  width: int
  height: int
  frames: tuple[int, ...]


# ZIP member order, not chronological order, determines each 32-image sample.
_SHORT = (11, 17, 44, 49, 53, 56, 89, 104, 112, 113, 118, 143, 158, 165, 172, 180,
          191, 213, 234, 242, 251, 265, 267, 269, 271, 272, 276, 282, 307, 314, 332, 335)
_LONG = (11, 49, 89, 104, 112, 165, 276, 282, 307, 363, 378, 379, 417, 455, 493, 552,
         587, 648, 653, 667, 675, 690, 706, 715, 768, 808, 844, 866, 878, 909, 983, 1013)
SAMPLES = {
  16: Sample(5457618458, 5627214879, "e22f5854e50c625d14acb61c13f1d135f7ecb9cce07ab1b556fb0323670bc5fd", 1224, 370, tuple(range(209))),
  17: Sample(4385508591, 4505566429, "ab4c18ef62246ae6fa81bb235413414af746e4657a3d96b4cb67cc434ff42e55", 1224, 370, tuple(range(145))),
  13: Sample(2197207547, 2224353045, "adaf07cc64bc5ddffdfcf2109c726c444b126e64350d8febac05ebd880fb45db", 1242, 375, _SHORT),
  18: Sample(3960635919, 3988161519, "8142e509219bea0b350792c631601f5aa5f787bb6e3596bb5ea79bfc8055d669", 1238, 374, _SHORT),
  19: Sample(1090491298, 1116585445, "c350ef4110a1d4983df6b64782600b21d77b536dcaf51635bf678f75a3239dfc", 1238, 374, _LONG),
}


def images(data: bytes, key: int, *, sample: Sample | None = None, camera: int = 2) -> dict[int, memoryview]:
  """Walk only pinned, uncompressed PNG members. No extraction, file paths or network I/O."""
  if camera not in (2, 3):
    raise ValueError("Expected a color camera")
  header = struct.Struct("<4s5H3I2H")
  frames = {}
  pos = 0
  while pos < len(data):
    if len(data) - pos < header.size:
      raise ValueError("Incomplete member")
    tag, _, flags, method, _, _, crc, size, raw, name_len, extra = header.unpack_from(data, pos)
    pos += header.size
    match = re.fullmatch(rb"training/image_%02d/%04d/([0-9]{6})\.png" % (camera, key), data[pos:pos + name_len])
    if tag != b"PK\x03\x04" or flags or method or raw != size or not match:
      raise ValueError("Unexpected member")
    frame = int(match[1])
    pos += name_len + extra
    payload = memoryview(data)[pos:pos + size]
    if len(payload) != size or zlib.crc32(payload) != crc or frame in frames:
      raise ValueError("Corrupt or duplicate frame")
    frames[frame] = payload
    pos += size
  expected = SAMPLES[key] if sample is None else sample
  if tuple(sorted(frames)) != expected.frames:
    raise ValueError("Incomplete sample")
  return frames


def squares(width: int, height: int) -> list[tuple[int, int, int, int]]:
  """Five overlapping native-aspect windows for the wide KITTI imagery."""
  if not height < width < 5 * height:
    raise ValueError("Expected a wide image covered by five squares")
  return [(x, 0, x + height, height) for x in (round(i * (width - height) / 4) for i in range(5))]


def extract(key: int, *, directory: Path, weights: Path, out: Path, square: bool, faster: bool, sample: Sample | None = None) -> str:
  torch = import_module("torch")
  vision = import_module("torchvision")
  image = import_module("PIL.Image")
  torch.set_num_threads(1)
  digest = FRCNN_SHA if faster else MODEL_SHA
  state = torch.load(io.BytesIO(verified(weights, digest)), map_location="cpu", weights_only=True)
  if faster:
    # Keep the pretrained architecture (frozen batch norm). Replace the downloader with pinned local bytes.
    choice = vision.models.detection.FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1
    with patch.object(type(choice), "get_state_dict", return_value=state):
      model = vision.models.detection.fasterrcnn_mobilenet_v3_large_fpn(weights=choice)
  else:
    model = vision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
    model.load_state_dict(state)
  model.eval()
  sample = SAMPLES[key] if sample is None else sample
  frames = images(verified(directory / f"{key:04d}.part", sample.digest), key, sample=sample)
  chunks: dict[str, list[np.ndarray]] = {"square": []} if square else {"full": [], "small": []}
  if faster:
    chunks = {"faster": []}
  with torch.inference_mode():
    for frame in sample.frames:
      with image.open(io.BytesIO(frames[frame])) as im:
        if im.format != "PNG" or im.size != (sample.width, sample.height):
          raise ValueError("Unexpected image format or size")
        tensor = vision.transforms.functional.to_tensor(im.convert("RGB"))
      for mode, rows in chunks.items():
        if square:
          boxes, scores = detect_windows(model, tensor, squares(sample.width, sample.height), torch, vision)
        else:
          boxes, scores = detect(model, tensor, False, torch, vision, small_only=mode == "small")
        mask = scores >= .25
        rows.append(np.column_stack((np.full(mask.sum(), frame), boxes[mask], scores[mask])))
  results = {mode: np.concatenate(rows) for mode, rows in chunks.items()}
  suffix = "-faster" if faster else "-square" if square else ""
  np.savez(out / f"{key:04d}{suffix}.npz", frames=sample.frames, source=sample.digest, model=digest, allow_pickle=False, **results)
  return f"{key:04d} {len(frames)} frames, " + ", ".join(f"{len(rows)} {mode}" for mode, rows in results.items())


def cached(directory: Path, key: int, mode: str, *, sample: Sample | None = None) -> np.ndarray:
  sample = SAMPLES[key] if sample is None else sample
  suffix = f"-{mode}" if mode in ("square", "faster") else ""
  digest = FRCNN_SHA if mode == "faster" else MODEL_SHA
  with np.load(directory / f"{key:04d}{suffix}.npz", allow_pickle=False) as cache:
    if (cache["source"].item() != sample.digest or cache["model"].item() != digest or
        not np.array_equal(cache["frames"], sample.frames) or mode not in ("full", "small", "square", "faster")):
      raise ValueError("Unexpected dataset, model, sample or mode")
    data = cache[mode]
  if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
    raise ValueError("Invalid cached array")
  t, b, s = data[:, 0], data[:, 1:5], data[:, 5]
  if not np.isin(t, sample.frames).all() or np.any(t[1:] < t[:-1]) or np.any((s < .25) | (s > 1)):
    raise ValueError("Invalid frame or score")
  if np.any(b[:, :2] < 0) or np.any(b[:, 2:] > [sample.width, sample.height]) or np.any(b[:, :2] >= b[:, 2:]):
    raise ValueError("Invalid box")
  return data


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("weights", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  modes = parser.add_mutually_exclusive_group()
  modes.add_argument("--faster", action="store_true", help="run the full-image Faster R-CNN MobileNetV3 comparison")
  modes.add_argument("--square", action="store_true", help="run only five square windows instead of both baselines")
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  run = partial(extract, directory=args.directory, weights=args.weights, out=args.out, square=args.square, faster=args.faster)
  with ProcessPoolExecutor(args.jobs) as pool:
    for report in pool.map(run, SAMPLES):
      print(report, flush=True)


if __name__ == "__main__":
  main()
