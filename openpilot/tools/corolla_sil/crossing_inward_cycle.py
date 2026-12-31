"""Challenge a two-interval motion filter with different error periods. Synthetic desktop-only SIL."""
import argparse
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import bound_report, crossing_inward as p, crossing_inward_noise as screen
from openpilot.tools.corolla_sil import crossing_inward_sil as sim, crossing_station_score as prev
from openpilot.tools.corolla_sil import moving_clearance, moving_replay as replay, moving_trace, recovery_single

CASES = ("z540_0", "z540_135", "z240_145", "z300_145")
PATTERNS = ("both", "double", "larger")
MODES = ("spread", *screen.MATCH)


def offsets(pattern, i):
  if pattern == "both":
    return screen.distort(pattern, i)
  if pattern not in ("double", "larger"):
    raise ValueError("Unexpected challenge")
  sign = -1 if i % 4 >= 2 else 1
  return sign*(.12 if pattern == "larger" else .06), sign*.06


class Bias(sim.Sensor):
  def __init__(self, name, pattern, cache, extra):
    super().__init__(name, cache, extra)
    self.pattern = pattern

  def capture(self, i, travel):
    data = super().capture(i, travel)
    dx, dz = offsets(self.pattern, i)
    x, z = screen.rays(self.raw.surface[min(i, sim.old.b.N-1)], travel)
    return p.Reading(data.original, p.positions(x+dx, z+dz))


class Instant(p.Monitor):
  def __init__(self, method):
    super().__init__("spread", 2)
    self.method = method

  def step(self, observation: p.Reading):
    base = self.prior.step(observation.original)
    motion = set() if self.method == "spread" else screen.entering(self.history, observation.patches, self.method)
    self.history.append(observation.patches)
    return tuple(sorted(motion.union(base)))


def run(sensor, method, archive):
  def make():
    stream = sim.Live(sensor, "spread", 2)
    stream.monitor = Instant(method)
    return stream

  candidates = list(range(len(archive)))
  live = make()
  for j in range(2*sim.END+1):
    if not candidates:
      break
    x = archive[candidates[0]][0].cols["x"][5*j]
    line = next((z for z in live.at(j, x) if z > x), None)
    candidates = [i for i in candidates if archive[i][1][j] == line]
  if candidates:
    idx = candidates[0]
  else:
    live = make()

    def factory(plan, speed, car):
      loop = replay.Replay(plan, speed, car)
      loop.selection = live
      return loop

    _, result, log = replay.execute(sensor.scene, live.plan, "nominal", loop_factory=factory)
    idx = len(archive)
    archive.append((result, [d.line for d in log]))
    print(idx+1, sensor.name, sensor.pattern, method, flush=True)
  result, choices = archive[idx]
  np.testing.assert_array_equal(result.cols["x"][::5], live.x)
  original = sim.old.sil.audit([obs.original.original for obs in live.frames], "margin", 2)
  for j, choice in enumerate(choices):
    i = j//2
    obs = live.frames[i-2] if i >= 2 else sim.EMPTY
    fixed = {18.} if original[i] else set()
    fixed.update(z for z in (obs.original.corners, obs.original.optical) if z is not None)
    if not fixed.issubset(live.sent[i]) or min((z for z in live.sent[i] if z > live.x[j]), default=None) != choice:
      raise ValueError("Lost previous stop or changed input")
  return idx, live


def study(root, reuse=()):
  reference = {r["scene"]: r for r in bound_report.read(root/"crossing_station.csv")
               if r["mode"] == "spread" and r["plant"] == "nominal" and r["delay"] == "2"}
  archive, used, cache, extra, rows = list(reuse), {}, {}, {}, []
  for name in CASES:
    for pattern in PATTERNS:
      sensor = Bias(name, pattern, cache, extra)
      gt = sensor.scene.gt
      base_idx, baseline = run(sensor, "spread", archive)
      base, ref = archive[base_idx]
      original = replay.score(gt, base, -replay.BUMPER)
      for mode in MODES:
        idx, _ = (base_idx, baseline) if mode == "spread" else run(sensor, mode, archive)
        used.setdefault(idx, len(used)+1)
        result, choices = archive[idx]
        info = replay.score(gt, result, -replay.BUMPER)
        edge = 18.+int(name[1:].split("_")[0])/100.
        code = prev.outcome(info, edge)
        if mode == "spread":
          moving_trace.verify({"result": code, "contact_s": info["contact_s"], "impact_kph": info["impact_kph"],
                               "end_m": info["advanced_m"]}, reference[name])
        delta = next((j/20. for j, (a, b) in enumerate(zip(ref, choices, strict=True)) if a != b), None)
        recovery_single.check_prefix(result, base, delta)
        first = delta if delta is not None and delta <= info["end_s"]+1e-10 else None
        if mode != "spread":
          prediction = screen.detect([f.patches for f in baseline.frames], base, ref, 2, original["end_s"], mode)
          if first != prediction[1] or (first is not None and choices[round(20*first)] != prediction[2]):
            raise ValueError("Frozen first difference disagrees with SIL")
        gap = moving_clearance.closest(gt[gt[:, 1] == 2], result.cols["x"]+replay.BUMPER)
        if gap is None or (gap[0] == 0.) != info["contact"]:
          raise ValueError("Clearance mismatch")
        onset = int(name.split("_")[1])
        too_early = first is not None and (onset == 0 or first < (onset+3)/10.)
        rows.append({"scene": name, "pattern": pattern, "mode": mode, "run": used[idx], "new_s": first,
                     "premature": int(too_early), "result": code, "contact_s": info["contact_s"], "impact_kph": info["impact_kph"],
                     "gap_m": gap[0], "end_m": info["advanced_m"], **prev.stopping(result, info["end_s"])})
  return rows


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  moving_trace.write(args.out/"crossing_inward_cycle.csv", study(args.reports))


if __name__ == "__main__":
  main()
