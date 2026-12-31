"""Offline sensitivity to similar borders in the Udacity traffic light crops.

The archive supplies no scene or time IDs. Similar backgrounds can merge
unrelated locations and dissimilar crops can hide repeated views. The graph
uses unlabelled images from both splits for this retrospective audit only.
No test crop enters the classifier library. Each test component is held out
separately, so this is a paired diagnostic, not a new independent test set.
"""
import argparse
from collections import Counter
import csv
from itertools import product
import math
from pathlib import Path

import numpy as np
from PIL import Image

from openpilot.tools.corolla_sil.light_color import COLORS, METHODS, OUTPUTS, Library, classify, fit, observe
from openpilot.tools.corolla_sil.light_data import Crop, load

# Fixed sensitivity checks in 8-bit RGB units, not tuned against classification outcomes.
LIMITS = (8, 16)
STRATA = ("direct", "indirect", "separate")


def borders(rgb: np.ndarray) -> np.ndarray:
  """Sample each outer sixth independently to avoid resampling the middle into the strips."""
  if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or rgb.shape[1] < 6 or not rgb.shape[0]:
    raise ValueError("Expected nonempty RGB bytes at least six pixels wide")
  w = rgb.shape[1] // 6
  strips = (Image.fromarray(part).resize((2, 24), Image.Resampling.BILINEAR) for part in (rgb[:, :w], rgb[:, -w:]))
  return np.concatenate([np.asarray(strip).ravel() for strip in strips])


def distances(vectors: np.ndarray) -> np.ndarray:
  """Pairwise sums of squared channel differences, exact for these short byte vectors."""
  if vectors.ndim != 2 or vectors.dtype != np.uint8 or not all(vectors.shape):
    raise ValueError("Expected a nonempty matrix of byte vectors")
  x = vectors.astype(np.float64)
  lengths = np.einsum("ij,ij->i", x, x)
  return lengths[:, None] + lengths[None, :] - 2. * (x @ x.T)


def components(links: np.ndarray) -> np.ndarray:
  """Undirected transitive closure, identified by the smallest index in each component."""
  if links.ndim != 2 or links.dtype != bool or not np.array_equal(links, links.T):
    raise ValueError("Expected symmetric boolean links")
  group = np.full(len(links), -1)
  for root in range(len(links)):
    if group[root] >= 0:
      continue
    group[root] = root
    stack = [root]
    while stack:
      new = np.flatnonzero(links[stack.pop()] & (group < 0))
      group[new] = root
      stack.extend(new.tolist())
  return group


def evaluate(crops: list[Crop]) -> tuple[list[dict], list[dict]]:
  """Evaluate the frozen standard-view methods with and without same-component training crops."""
  if len({c.key for c in crops}) != len(crops) or {c.split for c in crops} != {"training", "test"}:
    raise ValueError("Expected distinct keys, training and test crops")
  # The library also sorts by key. This makes its rows align with the training mask.
  ordered = sorted(crops, key=lambda c: c.key)
  train = [i for i, c in enumerate(ordered) if c.split == "training"]
  test = [i for i, c in enumerate(ordered) if c.split == "test"]
  library = fit([ordered[i] for i in train])
  vectors = np.stack([borders(c.rgb) for c in ordered])
  width = vectors.shape[1]
  squared = distances(vectors)
  nearest = squared[np.ix_(test, train)].argmin(axis=1)
  tensors = [observe(ordered[i].rgb, "standard") for i in test]
  baseline = [classify(library, x) for x in tensors]
  rows, totals = [], []
  for limit in LIMITS:
    links = squared <= limit ** 2 * width
    group = components(links)
    training, testing = Counter(group[train].tolist()), Counter(group[test].tolist())
    mixed = training.keys() & testing.keys()
    strata = Counter()
    for i, j, tensor, original in zip(test, nearest, tensors, baseline, strict=True):
      root = int(group[i])
      direct = int(links[i, train].sum())
      stratum = "direct" if direct else "indirect" if root in mixed else "separate"
      strata[stratum] += 1
      keep = group[train] != root
      retained = Library(library.vectors[keep], library.labels[keep])
      if len(retained.labels) < 5 or len(set(retained.labels)) != len(COLORS):
        raise ValueError("Component exclusion left too few training examples or removed an entire class")
      held = classify(retained, tensor)
      removed = np.bincount(library.labels[~keep], minlength=len(COLORS))
      rows.append({
        "limit": limit, "key": ordered[i].key, "truth": ordered[i].label, "stratum": stratum,
        "nearest_key": ordered[train[j]].key, "nearest_rmse": round(math.sqrt(squared[i, train[j]] / width), 6),
        "direct_train": direct, "group_key": ordered[root].key, "group_test": testing[root], "group_train": training[root],
        **{f"removed_{c}": int(removed[k]) for k, c in enumerate(COLORS)},
        **{f"{arm}_{k}": result[k] for arm, result in (("original", original), ("excluded", held)) for k in (*METHODS, "votes")},
      })
    totals.append({
      "limit": limit, "train": len(train), "test": len(test), "groups": len(training.keys() | testing.keys()),
      "test_groups": len(testing), "mixed_groups": len(mixed), "mixed_train": sum(training[k] for k in mixed),
      "mixed_test": sum(testing[k] for k in mixed), "cross_edges": int(links[np.ix_(test, train)].sum()),
      "largest_test_count": max(testing.values()), "most_removed": max(training[k] for k in testing),
      **{s: strata[s] for s in STRATA},
    })
  return rows, totals


def confusion(rows: list[dict]) -> list[dict]:
  """The three strata partition each original test set. Include empty denominators explicitly."""
  result = []
  for limit, stratum, arm, method, truth in product(LIMITS, ("all", *STRATA), ("original", "excluded"), METHODS, COLORS):
    counts = Counter(r[f"{arm}_{method}"] for r in rows if r["limit"] == limit and r["truth"] == truth and
                     (stratum == "all" or r["stratum"] == stratum))
    result.append({"limit": limit, "stratum": stratum, "arm": arm, "method": method, "truth": truth, "n": sum(counts.values()),
                   **{k: counts[k] for k in OUTPUTS}})
  return result


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("archive", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  rows, totals = evaluate(load(args.archive))
  args.out.mkdir(exist_ok=True, parents=True)
  for name, table in (("light_similarity", rows), ("light_similarity_groups", totals), ("light_similarity_confusion", confusion(rows))):
    with (args.out / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
      writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
      writer.writeheader()
      writer.writerows(table)
    print(name, len(table))


if __name__ == "__main__":
  main()
