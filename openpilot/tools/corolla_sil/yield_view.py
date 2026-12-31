"""Screen the first opportunity to request yielding on a fixed, unreactive approach.

Run only to the first opportunity or baseline contact. No counterfactual
motion, impact mitigation or real camera detection is inferred.
"""
import argparse
import csv
import itertools
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.junction import PLANTS, inputs
from openpilot.tools.corolla_sil.junction_conflicts import ACTORS, CENTERS, Actor
from openpilot.tools.corolla_sil.sim import Result
from openpilot.tools.corolla_sil.yield_trials import control, first_contact
from openpilot.tools.corolla_sil.yielding import FRAME, METHODS, SIGNALS, Camera, CrossingGate, Motion


@dataclass(frozen=True)
class Opportunity:
  seen: bool
  flag: bool
  yield_s: float | None


def screen(camera: Camera, method: str, x: np.ndarray, speed: np.ndarray, until: float) -> Opportunity:
  """x and speed are frame-aligned at 20 Hz. Do not count observations at contact."""
  gate = CrossingGate(method)
  seen = flag = False
  for i, (position, v) in enumerate(zip(x, speed, strict=True)):
    received = i * FRAME + camera.delay_ms
    if received >= until * 1000. - 1e-8 or i + camera.delay_ms // FRAME >= len(x):
      break
    frame = camera.sample(i * FRAME, position)
    seen |= frame is not None
    near = gate.update(frame, position, v)
    if near is not None:
      flag = True
      if x[i + camera.delay_ms // FRAME] < near:
        return Opportunity(seen, flag, received / 1000.)
  return Opportunity(seen, flag, None)


def summarize(r: Result, plant: str, actor: Actor, degrees: float, van: bool, delay: int, method: str) -> dict:
  ticks = np.arange(0, len(r.t), FRAME // 10)
  np.testing.assert_allclose(r.t[ticks], np.arange(len(ticks)) * FRAME / 1000.)
  x, v = r.cols["x"][ticks], r.cols["vEgo"][ticks]
  hazards = seen = flagged = acted = other = 0
  lead_times = []
  main_example = None
  for center in CENTERS:
    person = Motion(actor, center)
    hit, _ = first_contact(r.t, r.cols["x"], person)
    camera = Camera(person, delay_ms=delay, van=van, fov_deg=degrees)
    opportunity = screen(camera, method, x, v, hit if hit is not None else r.t[-1])
    if center == 5.75:
      main_example = opportunity.yield_s
    if hit is not None:
      hazards += 1
      seen += int(opportunity.seen)
      flagged += int(opportunity.flag)
      if opportunity.yield_s is not None:
        acted += 1
        lead_times.append(hit - opportunity.yield_s)
    elif opportunity.yield_s is not None:
      other += 1
  return {
    "plant": plant, "actor": actor.name, "fov_deg": degrees, "van": van, "delay_ms": delay, "method": method,
    "contacts_without_response": hazards, "seen_before": seen, "flag_before": flagged, "request_before": acted,
    "minimum_lead_s": min(lead_times, default=None), "maximum_lead_s": max(lead_times, default=None),
    "requests_without_baseline_contact": other, "center_575_request_s": main_example,
  }


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--csv", type=Path, required=True)
  args = parser.parse_args()
  with args.csv.open("w", newline="") as f:
    writer = None
    for plant in PLANTS:
      result = control(inputs(SIGNALS["green"], "right"), plant)
      for settings in itertools.product(ACTORS, (60, 90, 120), (False, True), (150, 350), METHODS):
        row = summarize(result, plant, *settings)
        if writer is None:
          writer = csv.DictWriter(f, fieldnames=list(row), lineterminator="\n")
          writer.writeheader()
        writer.writerow({k: round(value, 4) if isinstance(value, float) else value for k, value in row.items()})
      f.flush()


if __name__ == "__main__":
  main()
