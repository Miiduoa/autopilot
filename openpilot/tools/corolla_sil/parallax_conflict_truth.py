"""Retrospective attribution using oriented KITTI footprints. Never imported by the estimator."""
from collections import Counter
from dataclasses import dataclass

import numpy as np

from openpilot.tools.corolla_sil import parallax_side


@dataclass(frozen=True)
class Check:
  low: float
  high: float
  same: bool
  other: bool
  typed: bool
  chosen: bool | None


def touching(scene, xs, near):
  """Overlap between one or more .4 x 1 m columns and oriented XZ footprints, including contact."""
  if xs.ndim != 1 or not len(xs) or not np.isfinite(xs).all() or not 2.5 <= near < 7.5:
    raise ValueError("Invalid exposure")
  result = np.zeros((len(xs), len(scene.centers)), dtype=bool)
  centers = np.column_stack((xs, np.full(len(xs), near+.5)))
  half = np.array([.2, .5])
  for j in range(len(scene.centers)):
    axes = scene.axes[j, ::2, ::2]
    radius = scene.radius[j, ::2]
    diff = centers-scene.centers[j, ::2]
    primary = abs(diff) <= half+abs(axes) @ radius+1.e-9
    local = abs(diff @ axes) <= radius+half @ abs(axes)+1.e-9
    result[:, j] = (primary & local).all(axis=1)
  return result


def check(scene, people, pid, xs, near, decision):
  hits = touching(scene, xs, near)
  same = np.zeros(len(scene.centers), dtype=bool)
  if pid is not None:
    for p in people:
      if int(p[1]) == pid:
        same[parallax_side.identify(scene, p)] = True
  chosen = None
  if decision.reason == "enter":
    selected = xs == decision.witness.col
    if selected.sum() != 1:
      raise ValueError("Missing chosen column")
    chosen = bool(hits[selected][:, same].any())
  return Check(float(xs.min()), float(xs.max()), bool(hits[:, same].any()), bool(hits[:, scene.pedestrian & ~same].any()),
               bool(hits[:, ~scene.pedestrian].any()), chosen)


def attribution(rows, delay):
  for reason in ("depth", "lateral", "motion", "enter"):
    part = [r for r in rows if r.decision.reason == reason]
    positive = [r for r in part if r.frame.truth.person]
    codes = Counter(r.code("gated") for r in positive)
    selected = Counter(r.code("inward") for r in positive)
    yield {"delay": delay, "reason": reason, "total": len(part), "positive": len(positive),
           "same": sum(r.check.same for r in positive), "other": sum(r.check.other for r in positive),
           "typed": sum(r.check.typed for r in positive), "none": sum(not (r.check.same or r.check.other or r.check.typed) for r in positive),
           "chosen_same": sum(r.check.chosen for r in positive) if reason == "enter" else None,
           "outer_within": codes["w"], "outer_early3": codes["s"], "inward_within": selected["w"], "inward_late3": selected["x"],
           "inward_missing": selected["m"], "clear": sum(r.frame.truth.empty for r in part)}
