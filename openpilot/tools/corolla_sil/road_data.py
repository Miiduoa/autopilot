"""Stream and audit the KITTI Road training split on a PC, without extracting the ZIP."""
import argparse
from collections.abc import Iterator
import csv
from dataclasses import dataclass
import hashlib
from pathlib import Path
import zipfile

import numpy as np
from PIL import Image

# https://s3.eu-central-1.amazonaws.com/avg-kitti/data_road.zip
ROAD_SHA = "45508c51ba09020235eb714e71c7d3ef15b4551be06d996772ecc8a20fc34a34"
KEYS = tuple(f"{kind}_{i:06d}" for kind, count in (("um", 95), ("umm", 96), ("uu", 98)) for i in range(count))
_ROOT = "data_road/training/"


@dataclass(frozen=True, eq=False)
class Sample:
  """Native RGB pixels, calibration and int8 masks (-1 ignored, 0 background, 1 positive).

  Only um has an ego-lane mask. cam_to_road is the published Tr_cam_to_road
  with the homogeneous last row appended, in the original direction.
  """
  key: str
  rgb: np.ndarray
  p2: np.ndarray
  cam_to_road: np.ndarray
  road: np.ndarray
  lane: np.ndarray | None
  rect: np.ndarray
  road_ignored_blue: int = 0
  lane_ignored_blue: int = 0

  @property
  def rect_to_road(self) -> np.ndarray:
    """Transform rectified camera 0 coordinates to road coordinates."""
    return self.cam_to_road @ np.linalg.inv(self.rect)


def _paths(key: str) -> tuple[str, ...]:
  kind, index = key.split("_")
  paths = (f"{_ROOT}image_2/{key}.png", f"{_ROOT}calib/{key}.txt", f"{_ROOT}gt_image_2/{kind}_road_{index}.png")
  return (*paths, f"{_ROOT}gt_image_2/um_lane_{index}.png") if kind == "um" else paths


def _calibration(text: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
  def matrix(name: str, cols: int = 4) -> np.ndarray:
    rows = [s.split()[1:] for s in text.splitlines() if s.split()[:1] == [name + ":"]]
    if len(rows) != 1 or len(rows[0]) != 3 * cols:
      raise ValueError(f"Expected one 3 by {cols} {name}")
    result = np.array(rows[0], dtype=np.float64).reshape(3, cols)
    if not np.isfinite(result).all():
      raise ValueError(f"Non-finite {name}")
    return result

  p2 = matrix("P2")
  if (p2[0, 0] <= 0 or p2[1, 1] <= 0 or p2[0, 1] != 0 or p2[1, 0] != 0 or not np.array_equal(p2[2, :3], [0, 0, 1])):
    raise ValueError("Invalid P2 projection")
  pose = np.eye(4)
  pose[:3] = matrix("Tr_cam_to_road")
  rect = np.eye(4)
  rect[:3, :3] = matrix("R0_rect", 3)
  for name, rotation in (("Tr_cam_to_road", pose[:3, :3]), ("R0_rect", rect[:3, :3])):
    if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0) or np.linalg.det(rotation) <= 0:
      raise ValueError(f"Invalid {name} rotation")
  return p2, pose, rect


def _png(archive: zipfile.ZipFile, name: str) -> np.ndarray:
  with archive.open(name) as stream, Image.open(stream, formats=("PNG",)) as image:
    if image.mode != "RGB" or image.width > 1280 or image.height > 400:
      raise ValueError(f"Unexpected RGB format or size for {name}")
    return np.asarray(image)


def _mask(pixels: np.ndarray, shape: tuple[int, ...]) -> tuple[np.ndarray, int]:
  if pixels.shape != shape:
    raise ValueError("Image and annotation dimensions differ")
  red, green, blue = pixels.transpose(2, 0, 1)
  if green.any() or ((red != 0) & (red != 255)).any() or ((blue != 0) & (blue != 255)).any():
    raise ValueError("Invalid mask colors")
  # The archive includes pure blue. Red=0 takes precedence, even when blue=255.
  ignored = red == 0
  labels = (blue == 255).astype(np.int8)
  labels[ignored] = -1
  return labels, int(np.count_nonzero(ignored & (blue == 255)))


def load(path: Path) -> Iterator[Sample]:
  """Verify the complete archive before yielding the first training example."""
  with path.open("rb") as stream:
    if hashlib.file_digest(stream, "sha256").hexdigest() != ROAD_SHA:
      raise ValueError("Unexpected KITTI Road archive digest")
    stream.seek(0)
    with zipfile.ZipFile(stream) as archive:
      files = [m for m in archive.infolist() if m.filename.startswith(_ROOT) and not m.is_dir()]
      expected = {name for key in KEYS for name in _paths(key)}
      if len(files) != len(expected) or {m.filename for m in files} != expected:
        raise ValueError("Missing, duplicate or unexpected training member")
      if any(m.file_size > (8192 if m.filename.endswith(".txt") else 2**21) for m in files):
        raise ValueError("Oversized training member")
      for key in KEYS:
        image, calib, road_path, *lane_paths = _paths(key)
        p2, pose, rect = _calibration(archive.read(calib).decode("ascii"))
        rgb = _png(archive, image)
        road, road_blue = _mask(_png(archive, road_path), rgb.shape)
        lane, lane_blue = _mask(_png(archive, lane_paths[0]), rgb.shape) if lane_paths else (None, 0)
        yield Sample(key, rgb, p2, pose, road, lane, rect, road_blue, lane_blue)


def audit(samples: Iterator[Sample]) -> Iterator[dict]:
  """One row per image. Duplicate identity uses native dimensions and exact decoded RGB bytes."""
  seen: dict[tuple[int, int, str], str] = {}
  for sample in samples:
    height, width = sample.rgb.shape[:2]
    digest = hashlib.sha256(sample.rgb.tobytes()).hexdigest()
    first = seen.setdefault((width, height, digest), sample.key)
    road, lane = sample.road, sample.lane
    yield {
      "key": sample.key, "width": width, "height": height, "rgb_sha256": digest, "duplicate_of": first if first != sample.key else "",
      "fx": sample.p2[0, 0], "fy": sample.p2[1, 1], "cx": sample.p2[0, 2], "cy": sample.p2[1, 2], "cam_to_road_ty_m": sample.cam_to_road[1, 3],
      "road_positive": int(np.count_nonzero(road == 1)), "road_background": int(np.count_nonzero(road == 0)),
      "road_ignore": int(np.count_nonzero(road == -1)), "road_ignored_blue": sample.road_ignored_blue,
      "lane_positive": int(np.count_nonzero(lane == 1)) if lane is not None else "",
      "lane_background": int(np.count_nonzero(lane == 0)) if lane is not None else "",
      "lane_ignore": int(np.count_nonzero(lane == -1)) if lane is not None else "",
      "lane_ignored_blue": sample.lane_ignored_blue if lane is not None else "",
      "validity_mismatch": int(np.count_nonzero((lane == -1) != (road == -1))) if lane is not None else "",
      "lane_on_background": int(np.count_nonzero((lane == 1) & (road == 0))) if lane is not None else "",
      "lane_on_ignore": int(np.count_nonzero((lane == 1) & (road == -1))) if lane is not None else "",
    }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  if args.csv.exists() and args.csv.samefile(args.archive):
    parser.error("The output must differ from the archive")
  rows = list(audit(load(args.archive)))
  args.csv.parent.mkdir(parents=True, exist_ok=True)
  with args.csv.open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
  main()
