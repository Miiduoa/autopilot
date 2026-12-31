"""Offline colour classification on supplied vertical signal crops, never full-scene detection.

No classifier sees filenames, test labels, stop lines or vehicle state. The crops
are independent inputs for evaluation, not chronological frames of a drive.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

if TYPE_CHECKING:
  from openpilot.tools.corolla_sil.light_data import Crop

COLORS = ("red", "yellow", "green")
OUTPUTS = (*COLORS, "unknown")
METHODS = ("chroma", "neighbors", "agree")
VIEWS = ("standard", "small", "upper_loss", "gray")


def observe(rgb: np.ndarray, view: str) -> np.ndarray:
  """Return a normalized 24 x 12 RGB tensor. Perturbations affect inference only."""
  if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape) < 1:
    raise ValueError("Expected nonempty H x W x 3 RGB bytes")
  if view not in VIEWS:
    raise ValueError("Unsupported test condition")
  image = Image.fromarray(rgb)
  if view == "small":
    image = image.resize((4, 8), Image.Resampling.BILINEAR)
  tensor = np.asarray(image.resize((12, 24), Image.Resampling.BILINEAR), dtype=np.float64)
  if view == "upper_loss":
    tensor[:8] = 0.
  elif view == "gray":
    tensor[:] = tensor.mean(axis=2, keepdims=True)
  return tensor


def color_scores(tensor: np.ndarray) -> np.ndarray:
  """Average the top four colour contrasts in the middle eight columns."""
  r, g, b = tensor[:, 2:10].reshape(-1, 3).T
  scores = np.stack([r - np.maximum(g, b), np.minimum(r, g) - b - .3 * abs(r - g), g - r - .5 * abs(g - b)])
  return np.partition(scores, -4, axis=1)[:, -4:].mean(axis=1)


def features(tensor: np.ndarray) -> np.ndarray:
  """Local brightness and colour structure, in six rows and three columns."""
  cells = tensor.reshape(6, 4, 3, 4, 3).transpose(0, 2, 4, 1, 3).reshape(6, 3, 3, 16)
  mean = cells.mean(axis=-1)
  bright = np.partition(cells, -4, axis=-1)[..., -4:].mean(axis=-1)
  return np.concatenate([(a - a.mean(axis=(0, 1))).ravel() for a in (mean, bright)])


@dataclass(frozen=True)
class Library:
  vectors: np.ndarray
  labels: np.ndarray


def fit(crops: list["Crop"]) -> Library:
  if len(crops) < 5 or {c.split for c in crops} != {"training"} or {c.label for c in crops} != set(COLORS):
    raise ValueError("Expected training examples from all three classes")
  # Use the training key only for a deterministic tie break, never the label order.
  crops = sorted(crops, key=lambda c: c.key)
  return Library(np.stack([features(observe(c.rgb, "standard")) for c in crops]), np.array([COLORS.index(c.label) for c in crops]))


def classify(library: Library, tensor: np.ndarray) -> dict:
  if tensor.shape != (24, 12, 3) or not np.isfinite(tensor).all() or tensor.min() < 0. or tensor.max() > 255.:
    raise ValueError("Expected a normalized RGB tensor in byte range")
  scores = color_scores(tensor)
  best, second = np.argsort(-scores, kind="stable")[:2]
  margin = float(scores[best] - scores[second])
  chroma = COLORS[best] if scores[best] >= 24. and margin >= 8. else "unknown"
  delta = library.vectors - features(tensor)
  rank = np.argsort(np.einsum("ij,ij->i", delta, delta), kind="stable")[:5]
  nearest = library.labels[rank]
  counts = np.bincount(nearest, minlength=3)
  votes = int(counts.max())
  winner = COLORS[next(i for i in nearest if counts[i] == votes)]
  agree = winner if votes >= 4 and chroma == winner else "unknown"
  return {"chroma": chroma, "neighbors": winner, "agree": agree, "votes": votes,
          "contrast": round(float(scores[best]), 4), "margin": round(margin, 4)}


def evaluate(crops: list["Crop"]) -> list[dict]:
  if len({c.key for c in crops}) != len(crops) or {c.split for c in crops} != {"training", "test"}:
    raise ValueError("Expected two disjoint sets")
  library = fit([c for c in crops if c.split == "training"])
  rows = []
  for crop in crops:
    if crop.split == "test":
      for view in VIEWS:
        result = classify(library, observe(crop.rgb, view))
        rows.append({"key": crop.key, "truth": crop.label, "view": view, **result})
  return rows


def summary(rows: list[dict]) -> list[dict]:
  result = []
  for view in VIEWS:
    for method in METHODS:
      for truth in COLORS:
        counts = Counter(r[method] for r in rows if r["truth"] == truth and r["view"] == view)
        if not counts or not counts.keys() <= set(OUTPUTS):
          raise ValueError("Missing class or invalid prediction")
        result.append({"view": view, "method": method, "truth": truth, "n": sum(counts.values()), **{k: counts[k] for k in OUTPUTS}})
  return result


def main() -> None:
  from openpilot.tools.corolla_sil.light_data import load
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(parents=True, exist_ok=True)
  rows = evaluate(load(args.archive))
  for name, table in (("light_predictions", rows), ("light_confusion", summary(rows))):
    with (args.out / f"{name}.csv").open("w", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
      writer.writeheader()
      writer.writerows(table)
    print(name, len(table))


if __name__ == "__main__":
  main()
