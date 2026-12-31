"""Rescore each straight approach over a continuous range of actual stop line positions."""
import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import junction, junction_margin
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, CENTERS, RED_END, Actor
from openpilot.tools.corolla_sil.junction_resume import STATIONS
from openpilot.tools.corolla_sil.junction_window import GRID
from openpilot.tools.corolla_sil.moving_trace import write

LOW, HIGH = STATIONS[0], STATIONS[-1]


def contact_bands(t: np.ndarray, x: np.ndarray, actor: Actor) -> tuple[np.ndarray, np.ndarray]:
  """For each crossing time, return the closed interval of line positions with contact. Left > right means empty."""
  u = np.asarray(CENTERS) - actor.half_time
  w = np.asarray(CENTERS) + actor.half_time
  if t[0] > u[0] or t[-1] < w[-1] or np.any(np.diff(t) <= 0.) or np.any(np.diff(x) < 0.):
    raise ValueError("Need a complete forward approach")
  a, b = (s - junction.LINE for s in actor.bounds)
  if HIGH + b >= junction.TURN:
    raise ValueError("Contact could occur on a bend")
  return np.maximum(LOW, np.interp(u, t, x) - b), np.minimum(HIGH, np.interp(w, t, x) - a)


def widths(t, x, v, actor, bands, baseline):
  left, right = bands
  prev_left, prev_right = baseline
  both = np.maximum(0., np.minimum(right, prev_right) - np.maximum(left, prev_left))
  now = np.maximum(0., right - left)
  old = np.maximum(0., prev_right - prev_left)
  # With forward motion, first contact at zero speed either begins with
  # lateral overlap or at an isolated stop position (zero measure in S).
  u = np.asarray(CENTERS) - actor.half_time
  right_at_start = np.minimum(HIGH, np.interp(u, t, x) - (actor.bounds[0] - junction.LINE))
  stopped = np.where(np.interp(u, t, v) == 0., np.maximum(0., right_at_start - left), 0.)
  return {actor.name + "_" + k + "_mean_m": float(vals.mean()) for k, vals in
          (("hits", now), ("stopped", stopped), ("added", now-both), ("removed", old-both))}


def score(t, x, v, first: float, ms: int, plant: str) -> tuple[list[dict], list[dict]]:
  if not np.array_equal(t, np.arange(1001) * .01) or x.shape != (2, len(t)) or v.shape != x.shape:
    raise ValueError("Expected two full 100 Hz traces")
  if not np.isfinite([x, v]).all() or np.any(v < 0.) or np.any((np.diff(x) != 0.) & (v[:, 1:] == 0.) & (v[:, :-1] == 0.)):
    raise ValueError("Unexpected motion at zero speed or invalid trace")
  observed, _ = junction.at_station(t, x[0], v[0], LOW)
  if observed is None or not -1e-10 <= first - observed <= .05 + 1e-10:
    raise ValueError("Unexpected continuation")
  summaries, anchors = [], []
  prior_hits, prior_bands = {}, {}
  for i, method in enumerate(("pace", "continue")):
    pos, speed = x[i], v[i]
    stop = next(iter(np.flatnonzero((speed == 0.) & (t < RED_END))), None)
    restart = None if stop is None else next(iter(np.flatnonzero((speed > 0.) & (t > t[stop]))), None)
    info = {"onset_ms": ms, "plant": plant, "method": method, "grid": ms in GRID, "observed_crossing_s": observed,
            "continued_from_s": first if i else None, "stop_s": None if stop is None else float(t[stop]),
            "restart_s": None if restart is None else float(t[restart])}
    summary = {**info, "x_at_10_m": float(pos[-1]), "red_width_m": float(np.clip(pos[-1], LOW, HIGH) - LOW)}
    rows = {}
    for line in STATIONS:
      cross, kph = junction.at_station(t, pos, speed, line)
      rows[line] = {**info, "line_m": line, "crossing_s": cross, "crossing_kph": kph,
                    "before_green": cross is not None and cross < RED_END,
                    "stop_gap_m": None if stop is None else float(line - pos[stop])}
    for actor in ACTORS:
      left, right = bands = contact_bands(t, pos, actor)
      old_bands = prior_bands.setdefault(actor.name, bands)
      summary.update(widths(t, pos, speed, actor, bands, old_bands))
      for line, row in rows.items():
        sample = replace(actor, station=line + (actor.station - junction.LINE))
        metrics, hits = junction_margin.hits(t, pos, speed, sample)
        if set(np.flatnonzero((left <= line) & (line <= right))) != hits:
          raise ValueError("Time and space contact tests disagree")
        old = prior_hits.setdefault((line, actor.name), hits)
        row.update({actor.name + "_" + k: n for k, n in {"hits": len(hits), "stopped": metrics["stationary_contacts"],
                    "added": len(hits-old), "removed": len(old-hits), "max_kph": metrics["max_ego_kph"]}.items()})
    summaries.append(summary)
    anchors.extend(rows.values())
  return summaries, anchors


def load(directory: Path, ms: int, plant: str) -> tuple[list[dict], list[dict]]:
  with np.load(directory / f"{plant}_{ms}.npz", allow_pickle=False) as data:
    if ms != int(data["ms"]) or plant != str(data["plant"]):
      raise ValueError("Mismatched trace key")
    return score(data["t"], data["x"], data["v"], float(data["continued_from_s"]), ms, plant)


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summaries, anchors = [], []
  for plant in junction.PLANTS:
    prior = None
    for ms in GRID:
      summary, rows = load(args.directory, ms, plant)
      current = rows[-1]["before_green"]
      if prior is not None and current != prior:
        extra, checks = load(args.directory, ms-50, plant)
        summaries.extend(extra)
        anchors.extend(checks)
      summaries.extend(summary)
      anchors.extend(rows)
      prior = current
  args.out.mkdir(parents=True, exist_ok=True)
  write(args.out / "junction_window.csv", summaries)
  write(args.out / "junction_window_lines.csv", anchors)


if __name__ == "__main__":
  main()
