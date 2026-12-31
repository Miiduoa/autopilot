"""Read and audit pre-cropped traffic lights from the Udacity starter archive.

The accompanying notebook credits the MIT self-driving car course
(https://selfdrivingcars.mit.edu/) under CC BY-SA 4.0
(https://creativecommons.org/licenses/by-sa/4.0/). No frames are extracted.
"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from openpilot.tools.corolla_sil.pedestrian_eval import verified

COMMIT = "4aa5021368a0d220c035225676115fd476b906c0"
URL = f"https://codeload.github.com/udacity/iSDC-P5-traffic-light-classifier-starter-code/zip/{COMMIT}"
DATA_SHA = "c37a4e7964113473b41bd539501fc66503be0494f56389b1c5ca28762485579c"
PREFIX = f"iSDC-P5-traffic-light-classifier-starter-code-{COMMIT}/traffic_light_images/"
EXPECTED = {
  ("training", "red"): 723, ("training", "yellow"): 35, ("training", "green"): 429,
  ("test", "red"): 181, ("test", "yellow"): 9, ("test", "green"): 107,
}


@dataclass(frozen=True)
class Crop:
  key: str
  split: str
  label: str
  rgb: np.ndarray


def _read(archive: Path) -> tuple[list[Crop], dict[str, bytes]]:
  crops = []
  jpeg = {}
  with ZipFile(io.BytesIO(verified(archive, DATA_SHA))) as z:
    for member in z.infolist():
      name = member.filename
      if member.is_dir() or not name.startswith(PREFIX) or name.endswith("/.DS_Store"):
        continue
      match = re.fullmatch(r"([^/]+)/([^/]+)/([a-zA-Z0-9_-]+)\.jpg", name.removeprefix(PREFIX))
      if not match:
        raise ValueError(f"Unexpected crop member {name}")
      split, label, key = match.groups()
      if (split, label) not in EXPECTED or key in jpeg:
        raise ValueError(f"Unknown group or repeated crop key in {name}")
      raw = z.read(member)
      with Image.open(io.BytesIO(raw)) as image:
        if image.format != "JPEG" or image.mode != "RGB":
          raise ValueError(f"Expected an RGB JPEG for {key}")
        rgb = np.asarray(image)
        if rgb.dtype != np.uint8 or rgb.shape != (image.height, image.width, 3):
          raise ValueError(f"Invalid decoded crop for {key}")
      crops.append(Crop(key, split, label, rgb))
      jpeg[key] = hashlib.sha256(raw).digest()
  if Counter((c.split, c.label) for c in crops) != EXPECTED:
    raise ValueError("Unexpected traffic light counts")
  crops.sort(key=lambda c: (c.split, c.label, c.key))
  return crops, jpeg


def _pixels(crop: Crop) -> tuple[tuple[int, ...], bytes]:
  return crop.rgb.shape, hashlib.sha256(crop.rgb.tobytes()).digest()


def load(archive: Path) -> list[Crop]:
  """Read the original RGB crops at native resolution in split, label, key order."""
  crops, _ = _read(archive)
  if len({_pixels(c) for c in crops}) != len(crops):
    raise ValueError("Duplicate decoded traffic light image")
  return crops


def audit(archive: Path) -> list[dict]:
  """Compare original JPEG bytes and decoded RGB arrays including shape.

  Duplicate excess counts copies beyond one per unique value within a group.
  Cross counts include every crop with an identical counterpart in a different
  group, split or label. These counts can overlap.
  """
  crops, jpeg = _read(archive)
  groups = defaultdict(list)
  for c in crops:
    groups[c.split, c.label].append(c)
  rows = {}
  for (split, label), group in groups.items():
    sizes = {c.rgb.shape[:2] for c in group}
    heights, widths = zip(*sizes, strict=True)
    rows[split, label] = {
      "split": split, "label": label, "images": len(group), "distinct_sizes": len(sizes),
      "min_width": min(widths), "max_width": max(widths), "min_height": min(heights), "max_height": max(heights),
      "archive_sha256": DATA_SHA,
    }
  for prefix, fingerprints in (("jpeg", jpeg), ("rgb", {c.key: _pixels(c) for c in crops})):
    owners = defaultdict(set)
    for c in crops:
      owners[fingerprints[c.key]].add((c.split, c.label))
    for (split, label), group in groups.items():
      values = [fingerprints[c.key] for c in group]
      row = rows[split, label]
      row[prefix + "_duplicate_excess"] = len(values) - len(set(values))
      row[prefix + "_cross_group"] = sum(len(owners[v]) > 1 for v in values)
      row[prefix + "_cross_split"] = sum(any(s != split for s, _ in owners[v]) for v in values)
      row[prefix + "_cross_label"] = sum(any(y != label for _, y in owners[v]) for v in values)
  return list(rows.values())


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.resolve() == args.archive.resolve():
    parser.error("Choose a CSV path separate from the input archive")
  rows = audit(args.archive)
  args.csv.parent.mkdir(exist_ok=True, parents=True)
  with args.csv.open("w", encoding="utf-8", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
