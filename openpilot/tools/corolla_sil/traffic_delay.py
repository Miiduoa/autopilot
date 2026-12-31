"""Offline US-101 comparison of delayed virtual blind-spot indications.

The only output from the Corolla interface is a lane-change desire. Recorded
vehicles do not react. The gap proxy uses the labeled target lane and is scored
separately. Delay and packet losses are synthetic, not measured Toyota signals.
"""
import argparse
from collections import Counter
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil import lane_intent, ngsim, traffic
from openpilot.tools.corolla_sil.road_eval import write
from openpilot.tools.corolla_sil.traffic_intrusion import WIDTH, intersects

REPORTS = Path(__file__).resolve().parents[3] / "docs/altis/research"
MODES = ("current", "projected", "intrusion", "aligned")
TIMING = ("fresh", "delay", "burst")
EXAMPLES = (3, 16, 20, 41, 308, 467)


@dataclass(frozen=True)
class Sample:
  latest: int
  recent: int
  older: int
  age: float


def clock(tick: int, timing: str) -> Sample:
  """10 Hz relative to blinker onset. Dropped captures cannot supply velocity history either."""
  if timing not in TIMING or not 0 <= tick <= 20:
    raise ValueError("Unexpected blinker clock or timing assumption")

  def received(i: int) -> int:
    return -1 if timing == "burst" and 0 <= i <= 2 else i

  latest = received(tick - (0 if timing == "fresh" else 3))
  older, recent = received(latest - 5), received(latest - 2)
  # For capture 4, both nominal historical samples collapse to -1.
  # Capture 3 has arrived and is strictly between -1 and 4.
  if recent == older:
    recent = received(latest - 1)
  return Sample(latest, recent, older, (tick - latest) / 10.)


def warnings(data: np.ndarray, ego: int, others: np.ndarray, target: int, sample: Sample) -> tuple[bool, ...]:
  """Use the latest delivered frame and two earlier positions, no recorded velocity fields.

  ego and others index the latest delivered frame. Current, projected and
  intrusion start their tests at observation time. Only aligned advances
  the snapshot to decision time before sweeping the next two seconds.
  """
  ids = others[data[others, 0] != data[ego, 0]]
  if not len(ids):
    return (False,) * len(MODES)
  far, near = sample.latest - sample.older, sample.latest - sample.recent
  if not 0 < near < far or ego < far or data[ego - far, 0] != data[ego, 0]:
    raise ValueError("Missing ego history")
  # The source has contiguous ID blocks. Never dereference a different
  # vehicle's position when a track started too recently for a velocity.
  history = np.maximum(ids - far, 0)
  known = (ids >= far) & (data[history, 0] == data[ids, 0])
  center = (target - .5) * WIDTH
  pos = data[ids, 4:6] * traffic.FT - [center, data[ego, 5] * traffic.FT]
  velocity = np.zeros_like(pos)
  past = data[history[known], 4:6] * traffic.FT - [center, data[ego - far, 5] * traffic.FT]
  velocity[known] = (pos[known] - past) / (far / 10.)
  mid_x = data[ids[known] - near, 4] * traffic.FT - center
  x = pos[known, 0]
  inward = np.zeros(len(ids), dtype=bool)
  inward[known] = ((past[:, 0] - mid_x) * x > 0.) & ((mid_x - x) * x > 0.)

  in_lane = data[ids, 13] == target
  lower = np.full(len(ids), -traffic.LENGTH - 4.)
  upper = 2. + data[ids, 8] * traffic.FT

  def longitudinal(d, end):
    return bool((in_lane & (np.minimum(d, end) <= upper + 1e-9) & (np.maximum(d, end) >= lower - 1e-9)).any())

  def swept(p, edge):
    return intersects(p, velocity, np.column_stack((-edge, lower)), np.column_stack((edge, upper)))

  current = longitudinal(pos[:, 1], pos[:, 1])
  projected = longitudinal(pos[:, 1], pos[:, 1] + 2. * velocity[:, 1])
  intrusion = projected or bool(swept(pos, (WIDTH + data[ids, 9] * traffic.FT) / 2.).any())
  now = pos + sample.age * velocity
  aligned = longitudinal(now[:, 1], now[:, 1] + 2. * velocity[:, 1])
  aligned |= bool((~in_lane & inward & swept(now, np.full(len(ids), WIDTH / 2.))).any())
  return current, projected, intrusion, aligned


def signals(data: np.ndarray, order: np.ndarray, offsets: np.ndarray, event: traffic.Event, timing: str) -> dict[str, tuple[bool, ...]]:
  values = []
  for tick in range(21):
    sample = clock(tick, timing)
    ego = event.anchor - 20 + sample.latest
    frame = int(data[ego, 1])
    others = order[offsets[frame]:offsets[frame + 1]]
    values.append(warnings(data, ego, others, event.target, sample))
  # The 20 Hz model holds each 10 Hz decision for the next half frame.
  return {mode: tuple(values[k // 2][j] for k in range(41)) for j, mode in enumerate(MODES)}


def saved(name: str) -> dict:
  with (REPORTS / name).open(newline="") as f:
    return {(int(r["case"]), r.get("policy", "intrusion")): r for r in csv.DictReader(f)}


def evaluate(data: np.ndarray) -> list[dict]:
  controls = saved("traffic.csv") | saved("intrusion.csv")
  order = np.argsort(data[:, 1], kind="stable")
  frames = data[order, 1].astype(int)
  offsets = np.searchsorted(frames, np.arange(frames[-1] + 2))
  # Interface state is never shared. Identical full inputs yield identical
  # results in this isolated constant-speed fixture, even across events.
  simulate = lru_cache(maxsize=None)(lane_intent.replay)
  rows = []
  for number, event in enumerate(traffic.events(data), 1):
    case = traffic.prepare(data, order, offsets, event, number)
    control = controls[number, "absent"]
    if (case.gap_min is None or case.kind != control["kind"] or case.direction != control["direction"] or
        round(case.gap_min, 6) != float(control["gap_min"]) or round(case.speed * 3.6, 6) != float(control["speed_kph"])):
      raise ValueError("Event or exposure does not agree with the earlier replay")
    for timing in TIMING:
      inputs = signals(data, order, offsets, event, timing)
      for mode, signal in inputs.items():
        prior = mode if timing == "fresh" else "delayed" if timing == "delay" and mode == "current" else None
        if prior in case.signals and signal != case.signals[prior]:
          raise ValueError("Original warning sequence changed")
        outcome = simulate(case.speed, case.direction, signal)
        values = {"warning_at_nudge": signal[10], "request_s": outcome.request_s, "late_warning_s": outcome.late_bsm_s,
                  "persisted": outcome.persisted, "overlap_frames": outcome.overlap_frames}
        if prior is not None and prior != "aligned":
          if any(controls[number, prior][k] != ("" if v is None else str(v)) for k, v in values.items()):
            raise ValueError(f"Changed reference output for case {number} {prior}")
        rows.append({"case": number, "kind": case.kind, "timing": timing, "policy": mode, "gap_min": case.gap_min,
                     "closest_s": case.closest_s, "eligible": bool(control["request_s"]), **values})
    if number % 50 == 0:
      print(number, simulate.cache_info(), flush=True)
  if len(rows) != 482 * len(TIMING) * len(MODES):
    raise ValueError("Missing US-101 trials")
  print(len(rows), "scores", simulate.cache_info(), flush=True)
  return rows


def summarize(rows: list[dict]) -> tuple[list[dict], list[dict]]:
  by_key = {(r["case"], r["timing"], r["policy"]): r for r in rows}
  totals: dict[tuple, Counter] = {}
  residual = set(EXAMPLES)
  for r in rows:
    key = r["kind"], r["timing"], r["policy"]
    request, late = r["request_s"] is not None, r["late_warning_s"] is not None
    gap = r["gap_min"]
    close = gap <= 2.
    if request and close:
      residual.add(r["case"])
    if request and not r["eligible"]:
      raise ValueError("Unexpected request without baseline eligibility")
    blocked = r["eligible"] and not request and not close
    stats = Counter(cases=1, eligible=int(r["eligible"]), eligible_close=int(r["eligible"] and close),
                    requests=int(request), overlap=int(request and gap <= 0.), close=int(request and close),
                    near4=int(request and gap <= 4.), extra_blocks=int(blocked), late=int(late),
                    late_close=int(late and close), persisted=int(r["persisted"] is True))
    for other in ("projected", "intrusion"):
      before = by_key[r["case"], r["timing"], other]["request_s"] is not None
      stats[other + "_avoided_close"] = int(close and before and not request)
      stats[other + "_new_close"] = int(close and not before and request)
      stats[other + "_released_extra"] = int(not close and not before and request)
      stats[other + "_new_extra"] = int(not close and before and not request)
    totals.setdefault(key, Counter()).update(stats)
  summary = [{"kind": kind, "timing": timing, "policy": mode, **stats} for (kind, timing, mode), stats in totals.items()]
  return summary, [r for r in rows if r["case"] in residual]


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("path", type=Path)
  parser.add_argument("--out", type=Path, required=True)
  args = parser.parse_args()
  summary, examples = summarize(evaluate(ngsim.load(args.path)))
  args.out.mkdir(parents=True, exist_ok=True)
  write(args.out / "traffic_delay.csv", summary)
  write(args.out / "traffic_delay_cases.csv", examples)


if __name__ == "__main__":
  main()
