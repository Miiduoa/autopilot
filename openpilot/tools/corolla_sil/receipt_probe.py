"""Attribute delayed pedestrian reports after a desktop simulation. Never used for driving."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil import moving_recheck, moving_replay, moving_trace, recovery_recorded
from openpilot.tools.corolla_sil import receipt_trace
from openpilot.tools.corolla_sil.crowd_score import EPS, _first_contact
from openpilot.tools.corolla_sil.earliest_brake import optimistic
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_attribution import SOURCES
from openpilot.tools.corolla_sil.moving_eval import owners, reference
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Virtual, swept_observations
from openpilot.tools.corolla_sil.moving_projection import points
from openpilot.tools.corolla_sil.plant import ACCEL_MIN, CorollaPlant
from openpilot.tools.corolla_sil.simulated_car import Driver


@dataclass(frozen=True)
class Case:
  scene: moving_replay.Window
  plan: Virtual
  plant: str
  saved: dict


def tasks(directory: Path, cache: Path, reports: Path):
  for scene, plan, plant, saved in recovery_recorded.tasks(directory, cache, reports):
    if saved["source"] in SOURCES.values() and saved["method"].startswith("approach"):
      yield Case(scene, plan, plant, saved)


def run(case: Case):
  # No box attributes or oracle timing reach the policy.
  metrics, result, decisions = moving_replay.execute(case.scene, case.plan, case.plant)
  startup = camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
  details = moving_recheck.audit(case.plan, result.cols["x"], decisions, metrics["end_s"])
  moving_trace.verify({**metrics, **startup, **details}, case.saved)
  return result, decisions


@dataclass(frozen=True)
class Captures:
  first: dict[int, int]  # first in-window capture frame matched by 2D overlap
  reports: list[list[moving_trace.Box]]


def observations(directory: Path, cache: Path, work: list[Case]) -> dict:
  """Attribution only. Use in-window matches even if receipt would be past the clip."""
  data = kitti_labels.load(directory)
  motions = kitti_motion.load(directory)
  raw = kitti_regionlets.load(directory)
  result = {}
  for src, name in SOURCES.items():
    for key, motion in motions.items():
      seq = data[key]
      obs = reference(seq, raw[key]) if src == "public" else kitti_moving.track(cache, key, src)
      cloud = points(seq.p2, obs)
      owner = owners(seq, obs)
      windows = {(c.scene.start, c.scene.end, int(c.saved["method"].split("_")[-1]))
                 for c in work if c.scene.key == key and c.saved["source"] == name}
      for start, end, extra in sorted(windows):
        first: dict[int, int] = {}
        for i in np.flatnonzero((cloud[:, 0] >= start) & (cloud[:, 0] <= end) & (owner >= 0)):
          first.setdefault(int(owner[i]), int(cloud[i, 0]) - start)
        reports: list[list[moving_trace.Box]] = [[] for _ in range(end - start + 1)]
        received, indices, depths = swept_observations(cloud, motion, start, end)
        for stamp, index, z in zip(received, indices, depths, strict=True):
          at = int(stamp) + extra
          if at - LAG - extra != cloud[index, 0] - start:
            raise ValueError("Unexplained receipt time")
          if at < len(reports):
            reports[at].append(moving_trace.Box(at, int(owner[index]), float(z), None))
        result[name, key, start, end, extra] = Captures(first, reports)
  return result


def stages(gt: np.ndarray, person: int | None, stream: Captures, extra: int,
           tags: list[moving_trace.Tick], enabled: int) -> dict[str, int | None]:
  """Original event times on a 100 Hz clock, including events after the original contact."""
  label = int(np.min(gt[gt[:, 1] == person, 0])) if person is not None else None
  match = stream.first.get(person) if person is not None else None
  receipt = match + LAG + extra if match is not None else None
  cross = next((i for i, row in enumerate(stream.reports) if any(b.owner == person for b in row)), None)
  candidate = next((i for i, tick in enumerate(tags) if any(b.owner == person for b in tick.candidates)), None)
  chosen = next((i for i, tick in enumerate(tags) if any(b.owner == person for b in tick.chosen)), None)
  line = next((i for i, tick in enumerate(tags) if tick.chosen), None)
  chain = {name: None if t is None else 10 * t for name, t in
           (("label", label), ("capture", match), ("receipt", receipt), ("swept", cross))}
  chain["candidate"] = None if candidate is None else 5 * candidate
  chain["chosen"] = None if chosen is None else 5 * chosen
  previous = 0.
  for t in chain.values():
    if t is not None and t < previous:
      raise ValueError("Noncausal attribution sequence")
    previous = float("inf") if t is None else t
  return {"enabled": enabled, "any": None if line is None else 5 * line, **chain}


def grid(enabled: int, end_s: float) -> list[int]:
  """First engagement then every subsequent 100 ms camera tick through original contact."""
  return ([enabled] if enabled/100. <= end_s + EPS else []) + list(range(10*(enabled//10 + 1), int((end_s + EPS)*100) + 1, 10))


def response(result, plant: str, start: int) -> tuple[np.ndarray, int, bool]:
  """Preserve queued travel while moving. At rest, a nonpositive input cancels the launch timer."""
  delay = round(moving_replay.PLANTS[plant].brake_delay * 100)
  c = result.cols
  x = optimistic(result, plant, start)
  stop = c["v_true"][start] == 0.
  queued = c["v_true"][start:start+delay+1]
  launch = bool(np.any(np.diff((queued > 0.).astype(int)) > 0))
  if launch and not stop:
    raise ValueError("Unexpected stop and restart within a moving response queue")
  if stop:
    # CorollaPlant.step consults the current request (not the delayed one)
    # to clear launch_timer. A negative request holds standstill immediately.
    x[start:] = x[start]
  fixed = start if stop else start + delay
  if np.any(np.diff(x) < 0.) or np.any(x > c["x"] + 1e-8) or not np.array_equal(x[:fixed+1], c["x"][:fixed+1]):
    raise ValueError("Invalid movement or queued prefix")
  return x + BUMPER, fixed, launch


def audit_motion(result, plant: str, fronts: dict[int, np.ndarray]) -> None:
  """Check the analytic positions against a separate rollout of the desktop plant with its original request queue."""
  c = result.cols
  original = CorollaPlant(moving_replay.PLANTS[plant], v0=float(c["v_true"][0]))
  engage = round(Driver().engage_at * 100)
  if not fronts or min(fronts) < engage or max(fronts) >= len(result.t):
    raise ValueError("Comparison outside the active interval")
  for i in range(len(result.t)):
    if (original.x, original.v, original.a) != (c["x"][i], c["v_true"][i], c["a_true"][i]):
      raise ValueError(f"Original motion mismatch at sample {i}")
    if i in fronts:
      branch = deepcopy(original)
      x = np.empty(len(result.t)-i)
      for j in range(len(x)):
        x[j] = branch.x
        branch.step(ACCEL_MIN, True)
      if not np.allclose(fronts[i][i:], x + BUMPER, rtol=0., atol=1e-9):
        raise ValueError(f"Response mismatch at sample {i}")
    original.step(float(c["pcm_cmd"][i]), bool(c["permit_braking"][i]), driver_accel=0. if i < engage else None)


def evaluate(case: Case, stream: Captures, replay) -> list[dict]:
  """Score timing alternatives against every pedestrian, including subsequent contacts with others."""
  result, decisions = replay
  c = result.cols
  horizon = float(result.t[-1])
  tags = receipt_trace.tag(stream.reports, case.plan, c["x"], decisions, horizon)
  enabled = int(np.flatnonzero(c["enabled"])[0])
  extra = int(case.saved["method"].split("_")[-1])
  base = c["x"] + BUMPER
  launches: set[int] = set()
  fronts: dict[int, np.ndarray] = {}

  @lru_cache(maxsize=256)
  def curve(start: int):
    front, fixed, launch = response(result, case.plant, start)
    fronts[start] = front
    if launch:
      launches.add(start)
    return front, fixed

  def score_pose(name, gt) -> dict:
    when, ids, kind = _first_contact(gt, base, 0.)
    pid = ids[0] if ids else None
    end = horizon if when is None else when
    prefix = "gps_" if name == "gps" else ""
    moving_trace.verify({prefix+"contact": bool(ids), prefix+"contact_s": when}, case.saved)
    if not prefix:
      moving_trace.verify({"contact_id": pid, "contact_type": kind}, case.saved)
    if len(ids) > 1:
      raise ValueError("Multiple simultaneous first contacts require separate attribution")

    @lru_cache(maxsize=256)
    def check(start: int):
      front, fixed = curve(start)
      hit, people, side = _first_contact(gt, front, 0.)
      if when is not None and when <= fixed/100. + EPS and (hit, people, side) != (when, ids, kind):
        raise ValueError("Changed contact before any possible difference in motion")
      same = (pid in people or _first_contact(gt[gt[:, 1] == pid], front, 0.)[0] is not None) if pid is not None and people else False
      outcome = "0" if not people else "S" if pid in people else "B" if same else "D"
      return hit, people, side, outcome

    row = {k: case.saved[k] for k in ("run", "source", "method", "seq", "start", "end", "plant")}
    row.update(pose=name, contact_s=when, person=pid, kind=kind,
               moving=None if when is None else bool(np.interp(when, result.t, c["v_true"]) > 0.))
    times = stages(gt, pid, stream, extra, tags, enabled)
    for stage, stamp in times.items():
      fields = dict.fromkeys(("s", "start_s", "contact_s", "ids", "kind", "outcome"))
      if stamp is not None:
        fields["s"] = stamp / 100.
        start = max(stamp, enabled)
        if start/100. <= end + EPS:
          hit, people, side, outcome = check(start)
          fields.update(start_s=start/100., contact_s=hit, ids="+".join(map(str, people)) or None, kind=side, outcome=outcome)
        else:
          fields["outcome"] = "late"
      row.update({stage + "_" + key: value for key, value in fields.items()})
    ticks = [] if when is None else grid(enabled, end)
    mask = "".join(check(t)[3] for t in ticks)
    return {**row, "grid": mask, "reopened": ("0" in mask.lstrip("0")) if ticks else None,
            "last_clear_s": ticks[mask.rindex("0")]/100. if "0" in mask else None}

  rows = [score_pose("integrated", case.scene.gt), score_pose("gps", case.scene.gps_gt)]
  audit_motion(result, case.plant, fronts)
  for row in rows:
    row["curves"] = len(fronts)
    row["canceled_launch_s"] = "+".join(str(i/100.) for i in sorted(launches))
  curve.cache_clear()
  return rows


def analyse(work: list[Case], streams: dict, results) -> list[dict]:
  output = []
  for case, replay in zip(work, results, strict=True):
    saved = case.saved
    stream = streams[saved["source"], case.scene.key, case.scene.start, case.scene.end, int(saved["method"].split("_")[-1])]
    output.extend(evaluate(case, stream, replay))
    print(len(output)//2, saved["run"], flush=True)
  return output


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--csv", type=Path, required=True)
  parser.add_argument("--jobs", type=int, choices=range(1, 5), default=3)
  args = parser.parse_args()
  inputs = ("moving_selection", "moving_recheck")
  if args.csv.suffix != ".csv" or args.csv.resolve() in {(args.reports / f"{f}.csv").resolve() for f in inputs}:
    parser.error("Expected separate CSV output")
  work = list(tasks(args.directory, args.cache, args.reports))
  if len(work) != 108 or len({case.saved["run"] for case in work}) != len(work):
    raise ValueError("Incomplete detector comparisons")
  streams = observations(args.directory, args.cache, work)
  with ProcessPoolExecutor(args.jobs) as pool:
    rows = analyse(work, streams, pool.map(run, work))
  moving_trace.write(args.csv, rows)


if __name__ == "__main__":
  main()
