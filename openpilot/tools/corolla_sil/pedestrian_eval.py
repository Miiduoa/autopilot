"""Offline only. Score an independent, frozen COCO detector on Penn-Fudan photographs.
Run with the separate CPU environment described in docs/altis/RESEARCH.md.
No downloads, images saved, messages published, or conversion of boxes to brake requests.
"""
import argparse
import csv
import hashlib
import io
import re
import zipfile
from importlib import import_module
from pathlib import Path

import numpy as np

DATA_SHA = "9095a9613c95586f1c7f2a327d454833d16e0f5e17e5f83d35027ffd315b48e2"
MODEL_SHA = "a79551df90c79834bcd3bb3845ef9d966b5449a3a9b2833ae8404778ca5d65d2"
THRESHOLDS = (0.25, 0.5, 0.75)
SMALL_HEIGHT = 100  # native image pixels, independent of the model's internal rescaling


def verified(path: Path, expected: str) -> bytes:
  data = path.read_bytes()
  if hashlib.sha256(data).hexdigest() != expected:
    raise ValueError(f"Unexpected file digest for {path}")
  return data


def annotations(text: str) -> np.ndarray:
  # PASCAL file uses 1-based inclusive corners. Convert to 0-based half-open boxes.
  matches = re.findall(r"^Bounding box .*: \((\d+), (\d+)\) - \((\d+), (\d+)\)", text, flags=re.M)
  count = re.search(r"Objects with ground truth : (\d+)", text)
  if not matches or not count or int(count[1]) != len(matches):
    raise ValueError("Incomplete annotations")
  return np.array(matches, dtype=float) - [1., 1., 0., 0.]


def match(truth: np.ndarray, boxes: np.ndarray, scores: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
  """Greedy one-to-one matches in descending confidence order, IoU >= 0.5."""
  used = np.zeros(len(truth), dtype=bool)
  area = np.prod(truth[:, 2:] - truth[:, :2], axis=1)
  selected = np.flatnonzero(scores >= threshold)
  for i in selected[np.argsort(-scores[selected], kind="stable")]:
    box = boxes[i]
    size = np.minimum(truth[:, 2:], box[2:]) - np.maximum(truth[:, :2], box[:2])
    intersection = np.prod(np.maximum(size, 0.), axis=1)
    iou = intersection / (area + np.prod(box[2:] - box[:2]) - intersection)
    iou[used] = 0.
    if iou.max() >= .5:
      used[iou.argmax()] = True
  small = truth[:, 3] - truth[:, 1] < SMALL_HEIGHT
  return int(used.sum()), int(len(selected) - used.sum()), int(small.sum()), int((~used & small).sum())


def tiles(width: int, height: int) -> list[tuple[int, int, int, int]]:
  """Full image plus four 60% crops, with a 20% overlap across each central seam."""
  w, h = round(width * .6), round(height * .6)
  return [(0, 0, width, height)] + [(x, y, x + w, y + h) for x in (0, width - w) for y in (0, height - h)]


def detect(model, frame, tiled: bool, torch, vision, small_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
  height, width = frame.shape[-2:]
  windows = tiles(width, height) if tiled or small_only else [(0, 0, width, height)]
  return detect_windows(model, frame, windows, torch, vision, small_only)


def detect_windows(model, frame, windows: list[tuple[int, int, int, int]], torch, vision, small_only: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """Detect in native pixel windows, drop fragments at artificial edges, then merge."""
  height, width = frame.shape[-2:]
  boxes, scores = [], []
  for index, (x0, y0, x1, y1) in enumerate(windows):
    result = model([frame[:, y0:y1, x0:x1]])[0]
    selected = result["labels"] == 1
    b = result["boxes"] + torch.tensor([x0, y0, x0, y0])
    if index and small_only:
      selected &= b[:, 3] - b[:, 1] < SMALL_HEIGHT
    # Discard fragments clipped against an artificial boundary, keeping natural image edges.
    if x0:
      selected &= b[:, 0] > x0 + 2
    if y0:
      selected &= b[:, 1] > y0 + 2
    if x1 < width:
      selected &= b[:, 2] < x1 - 2
    if y1 < height:
      selected &= b[:, 3] < y1 - 2
    boxes.append(b[selected])
    scores.append(result["scores"][selected])
  merged_boxes, merged_scores = torch.cat(boxes), torch.cat(scores)
  if len(windows) > 1:
    keep = vision.ops.nms(merged_boxes, merged_scores, .5)
    merged_boxes, merged_scores = merged_boxes[keep], merged_scores[keep]
  return np.asarray(merged_boxes), np.asarray(merged_scores)


def main() -> None:
  ap = argparse.ArgumentParser(description=__doc__)
  ap.add_argument("archive", type=Path)
  ap.add_argument("weights", type=Path)
  ap.add_argument("--csv", type=Path, required=True)
  modes = ap.add_mutually_exclusive_group()
  modes.add_argument("--tiles", action="store_true", help="add four overlapping crops and suppress duplicate detections")
  modes.add_argument("--small-tiles", action="store_true", help="supplement the full image only with crop detections under 100 px tall")
  args = ap.parse_args()
  # Optional research packages are deliberately separate from C3X dependencies.
  torch = import_module("torch")
  vision = import_module("torchvision")
  image = import_module("PIL.Image")
  torch.set_num_threads(1)
  model = vision.models.detection.ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
  model.load_state_dict(torch.load(io.BytesIO(verified(args.weights, MODEL_SHA)), map_location="cpu", weights_only=True))
  model.eval()
  rows = []
  with zipfile.ZipFile(io.BytesIO(verified(args.archive, DATA_SHA))) as z, torch.inference_mode():
    names = sorted(n for n in z.namelist() if "/PNGImages/" in n and n.endswith(".png"))
    for name in names:
      stem = Path(name).stem
      truth = annotations(z.read(f"PennFudanPed/Annotation/{stem}.txt").decode())
      with image.open(io.BytesIO(z.read(name))) as im:
        x = vision.transforms.functional.to_tensor(im.convert("RGB"))
      # An intensity stress test only. It cannot reproduce night optics or rain.
      for condition, frame in (("original", x), ("dim", x * .25)):
        boxes, scores = detect(model, frame, args.tiles, torch, vision, small_only=args.small_tiles)
        for threshold in THRESHOLDS:
          hits, unmatched, small, missed_small = match(truth, boxes, scores, threshold)
          rows.append((stem, condition, threshold, len(truth), hits, len(truth) - hits, unmatched, small, missed_small))
  if len(names) != 170 or sum(row[3] for row in rows) != 423 * 2 * len(THRESHOLDS):
    raise RuntimeError("Incomplete evaluation")
  with args.csv.open("w", newline="") as f:
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(("image_id", "condition", "threshold", "labels", "matches", "misses", "unmatched", "small", "small_misses"))
    writer.writerows(rows)
  print("condition threshold labels matches misses unmatched small small_misses")
  for condition in ("original", "dim"):
    for threshold in THRESHOLDS:
      totals = np.sum([row[3:] for row in rows if row[1:3] == (condition, threshold)], axis=0)
      print(condition, threshold, *totals)


if __name__ == "__main__":
  main()
