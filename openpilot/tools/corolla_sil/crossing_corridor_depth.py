"""Post-failure extension. Compare an extra vehicle length and an increasing time allowance per section."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import crossing_body as b, crossing_body_sil as sil, crossing_corridor as c, crossing_rays as rays
from openpilot.tools.corolla_sil import crossing_side_score as prior, moving_replay, moving_trace, recovery_single

DEPTHS = tuple(n*.5 for n in range(-1, 10))
EXTRA = tuple("z540_"+str(t) for t in (*c.STARTS, 145))


def proof(boxes, travel):
  if boxes is None or travel >= rays.LINE:
    return 0., 0.
  front = travel+moving_replay.BUMPER
  if front >= b.MID+DEPTHS[0]:
    return 0., 0.
  measured = [(s, b.beams(boxes, front, s)) for s in (-1, 1)]
  widths = []
  for offset in DEPTHS:
    points = np.concatenate([b.view(front-offset, s, d, 12.) for s, d in measured])
    widths.append(b.span(points))
  # Reserve another 0.20 s/m, at an assumed lateral speed of 1.5 m/s.
  return min(widths), max(0., min(w-.3*max(0., z) for w, z in zip(widths, DEPTHS, strict=True)))


class Extended(c.Sweep):
  def __init__(self, name, pace, cache):
    super().__init__(name, False)
    self.name = name+("_paced" if pace else "_long")
    self.pace, self.cache = pace, cache

  def capture(self, i, travel):
    key = self.image[i], self.surface[i], travel
    if key not in self.cache:
      measured = super().capture(i, travel)
      widths = proof(self.surface[i], travel)
      self.cache[key] = measured, widths
    frame, widths = self.cache[key]
    if widths[1] > widths[0] or widths[0] > frame.long+1e-8:
      raise ValueError("Expanded check lost a prior veto")
    return replace(frame, long=widths[int(self.pace)])


def expand(batch):
  plant, delay, traces, original = batch
  archive = list(traces)
  pair = plant, delay
  # Add a longer-range challenge beyond the chosen stations, with the same 5-section control.
  _, _, _, extra = sil.trial(pair, (c.Sweep(name, True) for name in EXTRA), ("tail", "margin"), archive)
  cache = {}
  sensors = (Extended(name, pace, cache) for name in (*c.cases(), *EXTRA) for pace in (False, True))
  _, _, _, tests = sil.trial(pair, sensors, ("tail", "margin"), archive)
  compare = {(tag, rule): (archive[idx][0], flags) for tag, rule, idx, _, flags in (*original, *extra, *tests)}
  records = []
  for tag, rule, idx, frames, flags in (*extra, *tests):
    name, mode = tag.rsplit("_", 1)
    ref = name+("_long" if mode == "paced" else "_strip")
    result = archive[idx][0]
    diff = c.report.compare(result, flags, *compare[ref, rule])
    z = 0.
    if name.startswith("z"):
      pos, start = name.split("_")
      z = int(pos[1:])/100.
      if int(start):
        recovery_single.check_prefix(result, compare[pos+"_0_"+mode, rule][0], (int(start)+delay+1)/10.)
    gt = c.make(name).scene.gt
    stats = moving_replay.score(gt, result, -moving_replay.BUMPER)
    end = stats["end_s"]
    tail = prior.cross(result.t, result.cols["x"], rays.LINE+5.23+z, end)
    code = ({"front": "F", "side": "L"}[stats["contact_type"]] if stats["contact"]
            else "P" if stats["advanced_m"] > rays.LINE+5.23+z else "S" if stats["terminal_stop"] else "U")
    allow = (result.t[::10] <= end+1e-10) & (result.cols["x"][::10] < rays.LINE)
    release = moving_trace.first(np.r_[False, flags[:-1] & ~flags[1:]] & allow, 10)
    evidence = None if release is None else frames[round(release*10)-delay].long
    if evidence is not None and not evidence > b.required(rule, delay):
      raise ValueError("No visible support at release")
    records.append({"plant": plant, "delay": delay, "scene": name, "mode": mode, "rule": rule, "run": idx+1, "diff_s": diff,
                    "result": code, "release_s": release, "support_m": evidence, "tail_s": tail,
                    "contact_s": stats["contact_s"], "impact_kph": stats["impact_kph"]})
  return records


def run(pair):
  return expand(c.group(pair))


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--jobs", type=int, default=2)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  with ProcessPoolExecutor(max_workers=args.jobs) as pool:
    rows = [x for batch in pool.map(run, sil.prev.grid()) for x in batch]
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_corridor_depth.csv", rows)


if __name__ == "__main__":
  main()
