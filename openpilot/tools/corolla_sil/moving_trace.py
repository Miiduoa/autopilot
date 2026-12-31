"""Desktop-only audit of which anonymous stop line was used before first contact.

Capture-time matches and labels are attached for scoring only. This reuses
fixed images, detectors and paths. There is no live perception or vehicle IO.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import kitti_labels, kitti_motion, kitti_moving, kitti_regionlets
from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_attribution import SOURCES
from openpilot.tools.corolla_sil.moving_eval import owners, reference
from openpilot.tools.corolla_sil.moving_gate import BUMPER, Schedule, Virtual, swept_observations
from openpilot.tools.corolla_sil.moving_projection import anticipate, apply, points, predictions
from openpilot.tools.corolla_sil.moving_replay import PLANTS, WINDOWS, Decision, Window, execute, schedule, window
from openpilot.tools.corolla_sil.moving_virtual import controls
from openpilot.tools.corolla_sil.sim import Result

ARMS = {"either": (0, "moving"), "cross": (3, "early"), "recenter": (3, "virtual"),
        "combine": (3, "virtual"), "restart": (12, "restart")}


@dataclass(frozen=True)
class Box:
  received: int
  owner: int
  depth: float
  error: float | None

  @property
  def bound(self) -> float:
    return self.depth - BUMPER - .30


@dataclass(frozen=True)
class Trial:
  scene: Window
  plan: Schedule | Virtual
  plant: str
  baseline: dict
  matches: dict[int, int]
  boxes: list[list[Box]]


def prior(reports: Path, source: str, control: bool) -> dict:
  result = {}
  for method, (hold, prefix) in ARMS.items():
    if control:
      name = ("moving" if method == "cross" else prefix) + "_controls"
    else:
      name = f"{prefix}_{source}" + ("_replay" if prefix in ("moving", "early") else "")
    with (reports / f"{name}.csv").open(newline="") as f:
      for row in csv.DictReader(f):
        if (row["source"], row["method"], row["hold"]) != (SOURCES[source], method, str(hold)):
          continue
        key = (int(row["seq"]), int(row["start"]), int(row["end"]), method, row["plant"])
        if key in result:
          raise ValueError(f"Duplicate baseline {key}")
        result[key] = row
  return result


def trials(directory: Path, cache: Path, reports: Path):
  data = kitti_labels.load(directory)
  raw = kitti_regionlets.load(directory)
  for src, control in [(s, False) for s in SOURCES] + [("public", True)]:
    saved = prior(reports, src, control)
    windows = controls(reports / "moving_selection.csv") if control else WINDOWS
    motions = kitti_motion.load(directory, keys=sorted({k for k, _, _ in windows}))
    for key, motion in motions.items():
      seq = data[key]
      obs = reference(seq, raw[key]) if src == "public" else kitti_moving.track(cache, key, src)
      captures = points(seq.p2, obs)
      forecasts = predictions(captures, motion)
      fixed = {f.method: f for f in forecasts + anticipate(forecasts) if f.method in ("either", "cross")}
      owner = owners(seq, obs)
      for k, start, end in windows:
        if key != k:
          continue
        scene = window(k, start, end, seq.people, motion)
        rows = np.flatnonzero((captures[:, 0] >= start) & (captures[:, 0] + LAG <= end))
        received = captures[rows, 0].astype(int) - start + LAG
        z = apply(scene.poses[received - LAG], captures[rows, 2:])[:, 2]
        matches: dict[int, int] = {}
        for t, pid in zip(received, owner[rows], strict=True):
          if pid >= 0:
            matches.setdefault(int(pid), int(t))
        truth = {(int(g[0]), int(g[1])): float(g[8]) for g in scene.gt}
        baseline = schedule(start, scene.poses, captures, fixed["cross"], 3)
        swept = swept_observations(captures, motion, start, end)
        depths: list[list[float]] = [[] for _ in scene.poses]
        for frame, depth in zip(swept[0], swept[2], strict=True):
          depths[frame].append(float(depth))
        virtual = tuple(tuple(sorted(group)) for group in depths)
        for method, (hold, _) in ARMS.items():
          plan: Schedule | Virtual
          if method in fixed:
            pred = fixed[method]
            if not np.array_equal(pred.frame, captures[pred.index, 0] + LAG):
              raise ValueError("Wrong delivery times")
            use = np.isin(rows, pred.index[pred.selected])
            chosen = received[use], rows[use], z[use]
            plan = schedule(start, scene.poses, captures, pred, hold)
          else:
            chosen = swept
            plan = Virtual(virtual, method == "combine", reference=baseline, stopped_hold=hold if method == "restart" else None)
          boxes: list[list[Box]] = [[] for _ in scene.poses]
          for frame, index, depth in zip(*chosen, strict=True):
            pid = int(owner[index])
            error = float(depth) - truth[int(frame) - LAG, pid] if pid >= 0 else None
            boxes[frame].append(Box(int(frame), pid, float(depth), error))
          for plant in PLANTS:
            yield Trial(scene, plan, plant, saved.pop((k, start, end, method, plant)), matches, boxes)
    if saved:
      raise ValueError("Unexpected baseline windows")


def verify(metrics: dict, saved: dict) -> None:
  for key, value in metrics.items():
    expected = "" if value is None else str(round(value, 5) if isinstance(value, float) else value)
    if saved[key] != expected:
      raise ValueError(f"Replay changed {key}: {expected} vs {saved[key]}")


@dataclass(frozen=True)
class Tick:
  candidates: tuple[Box, ...]
  chosen: tuple[Box, ...]  # keep all ties, never break ties by looking at ground truth
  loss: str | None


def tag(boxes: list[list[Box]], plan: Schedule | Virtual, hold: int, travel: np.ndarray,
        decisions: list[Decision], end_s: float) -> list[Tick]:
  """Independently rebuild tagged history. Check the actual pre-forecast inputs every 50 ms."""
  if isinstance(plan, Virtual) and plan.recheck:
    raise ValueError("Use moving_recheck.audit for deferred candidates without capture-time attribution")
  if (len(boxes) != len(plan) or len(decisions) != 2 * len(boxes) - 1 or len(travel) != 5 * (len(decisions) - 1) + 1 or
      not 0. <= end_s <= (len(boxes) - 1) / 10. + 1e-10):
    raise ValueError("Inconsistent trajectory")
  live: tuple[Box, ...] = ()
  tagged: list[Tick] = []
  virtual = isinstance(plan, Virtual)
  for i, decision in enumerate(decisions):
    if i / 20. > end_s + 1e-10:
      break
    x = travel[5 * i]
    incoming: tuple[Box, ...] = ()
    if i % 2 == 0:
      f = i // 2
      if any(b.received != f or f < LAG for b in boxes[f]):
        raise ValueError("Wrong capture time")
      incoming = tuple(b for b in boxes[f] if not virtual or 0. < b.depth - x <= 35.)
      lifetime = hold
      if isinstance(plan, Virtual):
        stationary = i > 0 and x == travel[5 * i - 10]
        lifetime = (plan.stopped_hold if plan.stopped_hold is not None and stationary and any(b.bound > x for b in live)
                    else plan.hold)
      if incoming and not (isinstance(plan, Virtual) and plan.combine):
        live = ()
      live = tuple(b for b in live if f - b.received <= lifetime) + incoming
    bounds = [b.bound for b in live]
    expected = min((z for z in bounds if z > x), default=None)
    if decision.candidates != tuple(sorted(set(bounds) if virtual else bounds)) or expected != decision.line:
      raise ValueError(f"Unexplained replay input at tick {i}")
    chosen = tuple(b for b in live if b.bound == expected)
    loss = None
    if not chosen and tagged and tagged[-1].chosen:
      loss = "passed" if any(b in live for b in tagged[-1].chosen) else "replaced" if incoming else "expired"
    tagged.append(Tick(live, chosen, loss))
  return tagged


def first(mask: np.ndarray, hz=20) -> float | None:
  hits = np.flatnonzero(mask)
  return int(hits[0]) / hz if hits.size else None


def contact_trace(ticks: list[Tick], pid: int | None, matches: dict[int, int], decisions: list[Decision],
                  result: Result, end_s: float) -> dict:
  """Split the candidate ticks into three disjoint states for each first-contact person."""
  present = np.array([any(b.owner == pid for b in tick.candidates) for tick in ticks])
  ahead = np.array([any(b.owner == pid and b.bound > result.cols["x"][5 * i] for b in tick.candidates)
                    for i, tick in enumerate(ticks)])
  adopted = np.array([any(b.owner == pid for b in tick.chosen) for tick in ticks])
  enabled = result.cols["enabled"][::5][:len(ticks)] > 0.
  stamp = matches.get(pid) if pid is not None else None
  appear = stamp / 10. if stamp is not None and stamp / 10. <= end_s + 1e-10 else None
  chosen = first(adopted)
  active = first(adopted & enabled)
  last = int(np.flatnonzero(adopted)[-1]) / 20. if chosen is not None else None
  info = {
    "match_s": appear, "candidate_s": first(present), "ahead_s": first(ahead), "chosen_s": chosen,
    "enabled_chosen_s": active, "last_chosen_s": last, "lead_s": end_s - chosen if chosen is not None else None,
    "chosen_ticks": int(adopted.sum()), "nearer_ticks": int((ahead & ~adopted).sum()), "behind_ticks": int((present & ~ahead).sum()),
    "chosen_at_end": bool(adopted[-1]), "chosen_held_ticks": sum(any(b.owner == pid and b.received < i // 2 for b in t.chosen)
                                                              for i, t in enumerate(ticks)),
  }
  # Snapshot at first choice during cruise, not a latency or causal estimate.
  snapshot = dict.fromkeys(("gap_m", "error_m", "kph", "forecast", "a_target", "pcm_held", "a_true"))
  if active is not None:
    i = round(active * 20.)
    j = i * 5
    tied = [b for b in ticks[i].chosen if b.owner == pid]
    snapshot.update(gap_m=tied[0].bound - float(result.cols["x"][j]), error_m=tied[0].error if len(tied) == 1 else None,
                    kph=float(result.cols["v_true"][j]) * 3.6, forecast=decisions[i].acceleration,
                    a_target=float(result.cols["a_target"][j]), pcm_held=float(result.cols["pcm_cmd"][j]),
                    a_true=float(result.cols["a_true"][j]))
  fields = {**info, **snapshot}
  return {"person": pid, **(fields if pid is not None else dict.fromkeys(fields))}


def timeline(ticks: list[Tick], result: Result, end_s: float) -> dict:
  ids = [{b.owner for b in tick.chosen if b.owner >= 0} for tick in ticks]
  errors = [b.error for tick in ticks for b in tick.chosen if b.error is not None]
  keep = result.t <= end_s + 1e-10
  c = result.cols
  return {
    "ticks": len(ticks), "used_ticks": sum(bool(t.chosen) for t in ticks),
    "ties": sum(len(t.chosen) > 1 for t in ticks), "unmatched_only": sum(bool(t.chosen) and not p for t, p in zip(ticks, ids, strict=True)),
    "switches": sum(bool(a and b and a.isdisjoint(b)) for a, b in pairwise(ids)),
    "held_only": sum(bool(t.chosen) and all(b.received < i // 2 for b in t.chosen) for i, t in enumerate(ticks)),
    "matched_boxes": len(errors), "sum_abs_error_m": sum(map(abs, errors), 0.), "sum_error_m": sum(errors, 0.),
    **{f"lost_{why}": sum(t.loss == why for t in ticks) for why in ("expired", "passed", "replaced")},
    "enabled_s": first(keep & (c["enabled"] > 0.), 100),
    "plan_decel_s": first(keep & (c["enabled"] > 0.) & (c["a_target"] <= -.5), 100),
    "pcm_decel_s": first(keep & (c["enabled"] > 0.) & (c["acc_sent"] > 0.) & (c["pcm_cmd"] <= -.5), 100),
    "plant_decel_s": first(keep & (c["enabled"] > 0.) & (c["a_true"] <= -.5), 100),
  }


def restarts(ticks: list[Tick], result: Result, end_s: float) -> list[dict]:
  """One row per departure. Truncate at next stop, first contact or clip end."""
  c = result.cols
  v = c["v_true"]
  last = int(np.flatnonzero(result.t <= end_s + 1e-10)[-1])
  starts = np.flatnonzero((v[:last] == 0.) & (v[1:last + 1] > 0.)) + 1
  stopped = np.flatnonzero(v == 0.)
  rows = []
  for j in starts:
    start = int(j)
    stop = int(stopped[stopped >= j][0]) if np.any(stopped >= j) else last
    finish = min(last, stop)
    previous = int(np.flatnonzero(v[:start] > 0.)[-1]) + 1 if np.any(v[:start] > 0.) else 0
    losses = [i for i, t in enumerate(ticks) if previous <= i * 5 <= start and t.loss]
    lost = losses[-1] if losses else None
    before = ticks[lost - 1].chosen if lost is not None else ()
    recovered = next((i for i, t in enumerate(ticks) if lost is not None and lost < i and i * 5 <= finish and t.chosen), None)
    when = slice(start, finish + 1)
    plan = c["a_target"][when]
    pcm = c["pcm_cmd"][when]
    actual = c["a_true"][when]
    rows.append({
      "stopped_s": previous / 100., "restart_s": start / 100., "finish_s": finish / 100.,
      "stopped_again": bool(v[finish] == 0.), "travel_m": float(c["x"][finish] - c["x"][start]),
      "max_kph": float(v[when].max()) * 3.6, "line_at_restart": bool(ticks[start // 5].chosen),
      "loss_s": lost / 20. if lost is not None else None, "loss": ticks[lost].loss if lost is not None else None,
      "prior_owners": "+".join(map(str, sorted({b.owner for b in before}))) or None,
      "prior_line_m": before[0].bound if before else None, "recover_s": recovered / 20. if recovered is not None else None,
      "recover_owners": "+".join(map(str, sorted({b.owner for b in ticks[recovered].chosen}))) if recovered is not None else None,
      "negative_plan_samples": int((plan < 0.).sum()), "negative_pcm_samples": int((pcm < 0.).sum()),
      "negative_actual_samples": int((actual < 0.).sum()), "min_plan": float(plan.min()), "min_pcm": float(pcm.min()),
      "min_actual": float(actual.min()),
    })
  return rows


def audit(trial: Trial, metrics: dict, result: Result, decisions: list[Decision]) -> tuple[list[dict], list[dict]]:
  verify(metrics, trial.baseline)
  end_s = metrics["end_s"]
  identity = {k: trial.baseline[k] for k in ("seq", "start", "end", "plant", "source", "method", "hold")}
  outcomes = {k: metrics[k] for k in ("end_s", "contact", "contact_ids", "contact_type", "impact_kph", "gps_contact",
                                      "stop_s", "terminal_stop", "restarts", "peak_decel", "advanced_m")}
  ticks = tag(trial.boxes, trial.plan, int(identity["hold"]), result.cols["x"], decisions, end_s)
  summary = timeline(ticks, result, end_s)
  events = restarts(ticks, result, end_s)
  if (summary["used_ticks"] != metrics["waiting_ticks"] or len(events) != metrics["restarts"] or
      sum(bool(t.candidates) and not t.chosen for t in ticks) != metrics["passed_ticks"]):
    raise ValueError("Inconsistent trace totals")
  people = [int(s) for s in metrics["contact_ids"].split("+")] if metrics["contact_ids"] else [None]
  rows = [{**identity, **outcomes, **summary, **contact_trace(ticks, p, trial.matches, decisions, result, end_s)} for p in people]
  return rows, [{**identity, **outcomes, **row} for row in events]


def run(trial: Trial) -> tuple[list[dict], list[dict]]:
  return audit(trial, *execute(trial.scene, trial.plan, trial.plant))


def write(path: Path, rows: list[dict]) -> None:
  with path.open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
      writer.writerow({k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()})


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  parser.add_argument("--cache", type=Path, required=True)
  parser.add_argument("--reports", type=Path, required=True)
  parser.add_argument("--out", type=Path, required=True)
  parser.add_argument("--jobs", type=int, default=2)
  args = parser.parse_args()
  tasks = list(trials(args.directory, args.cache, args.reports))
  with ProcessPoolExecutor(args.jobs) as pool:
    traces, departures = zip(*pool.map(run, tasks), strict=True)
  args.out.mkdir(parents=True, exist_ok=True)
  write(args.out / "moving_trace.csv", [row for group in traces for row in group])
  write(args.out / "moving_departures.csv", [row for group in departures for row in group])


if __name__ == "__main__":
  main()
