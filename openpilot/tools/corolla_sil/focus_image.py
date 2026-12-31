"""Extra small-person proposals at a fixed image scale. Offline CPU experiment only."""
import argparse
from importlib import import_module
import io
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_detect, kitti_moving
from openpilot.tools.corolla_sil.pedestrian_eval import MODEL_SHA, SMALL_HEIGHT, detect_windows, verified

SAMPLES = {**kitti_moving.SAMPLES, **{k: kitti_detect.SAMPLES[k] for k in (16, 17, 13, 18)}}


def crops(width, height):
  """Three overlapping squares at the middle of the image. Independent of boxes and camera motion."""
  size = round(.6*height)
  step = round(.35*height)
  if not 0 < step < size < height or size+2*step > width:
    raise ValueError("Expected a wide image")
  y, x = (height-size)//2, (width-size)//2
  return [(x+i*step, y, x+i*step+size, y+size) for i in (-1, 0, 1)]


def infer(directory, key, model, torch, vision, image, sample):
  frames = kitti_detect.images(verified(directory/f"{key:04d}.part", sample.digest), key, sample=sample)
  windows = crops(sample.width, sample.height)
  rows = []
  with torch.inference_mode():
    for frame in sample.frames:
      with image.open(io.BytesIO(frames[frame])) as im:
        if im.format != "PNG" or im.size != (sample.width, sample.height):
          raise ValueError("Unexpected image format or size")
        tensor = vision.transforms.functional.to_tensor(im.convert("RGB"))
      boxes, scores = detect_windows(model, tensor, windows, torch, vision)
      keep = (scores >= .25) & (boxes[:, 3]-boxes[:, 1] < SMALL_HEIGHT)
      rows.append(np.column_stack((np.full(keep.sum(), frame), boxes[keep], scores[keep])))
  return np.concatenate(rows)


def cached(out, key, *, sample=None):
  sample = SAMPLES[key] if sample is None else sample
  with np.load(out/f"{key:04d}-focus.npz", allow_pickle=False) as a:
    if (a["source"].item() != sample.digest or a["model"].item() != MODEL_SHA or a["height"].item() != SMALL_HEIGHT or
        not np.array_equal(a["frames"], sample.frames) or not np.array_equal(a["windows"], crops(sample.width, sample.height))):
      raise ValueError("Unexpected cache provenance")
    data = a["focus"]
  if data.ndim != 2 or data.shape[1] != 6 or not np.isfinite(data).all():
    raise ValueError("Malformed detection matrix")
  t, b, s = data[:, 0], data[:, 1:5], data[:, 5]
  if (not np.isin(t, sample.frames).all() or (np.diff(t) < 0.).any() or (s < .25).any() or (s > 1.).any() or
      (b[:, :2] >= b[:, 2:]).any() or (b[:, 3]-b[:, 1] >= SMALL_HEIGHT).any()):
    raise ValueError("Malformed small box or score")
  interior = np.zeros(len(b), dtype=bool)
  for x0, y0, x1, y1 in crops(sample.width, sample.height):
    interior |= (b[:, 0] > x0+2) & (b[:, 1] > y0+2) & (b[:, 2] < x1-2) & (b[:, 3] < y1-2)
  if not interior.all():
    raise ValueError("Box outside crop or on an artificial seam")
  return data


def generate(args, samples):
  torch = import_module("torch")
  vision = import_module("torchvision")
  image = import_module("PIL.Image")
  torch.set_num_threads(1)
  state = torch.load(io.BytesIO(verified(args.weights, MODEL_SHA)), map_location="cpu", weights_only=True)
  model = vision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
  model.load_state_dict(state)
  model.eval()
  args.out.mkdir(exist_ok=True, parents=True)
  for key in args.keys:
    sample = samples[key]
    data = infer(args.directory, key, model, torch, vision, image, sample)
    np.savez(args.out/f"{key:04d}-focus.npz", frames=sample.frames, source=sample.digest, model=MODEL_SHA,
             windows=crops(sample.width, sample.height), height=SMALL_HEIGHT, focus=data)
    np.testing.assert_array_equal(cached(args.out, key, sample=sample), data)
    print(key, len(sample.frames), len(data), flush=True)


def parser_for(samples):
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("weights", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--keys", type=int, choices=sorted(samples), nargs="+", required=True)
  return parser


if __name__ == "__main__":
  generate(parser_for(SAMPLES).parse_args(), SAMPLES)
