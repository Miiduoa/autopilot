"""Offline attribution of delayed, rechecked depth reports to capture-time boxes.

The input rows and Box.received already include all delivery delays. Rebuild
anonymous selection from the recorded trajectory before attaching any matches.
"""
import numpy as np

from openpilot.tools.corolla_sil.kitti_occupancy import LAG
from openpilot.tools.corolla_sil.moving_gate import Virtual
from openpilot.tools.corolla_sil.moving_replay import Decision
from openpilot.tools.corolla_sil.moving_trace import Box, Tick


def tag(boxes: list[list[Box]], plan: Virtual, travel: np.ndarray, decisions: list[Decision], end_s: float) -> list[Tick]:
  """Check every 20 Hz decision, returning only ticks through first contact or the scoring cutoff."""
  n = len(plan)
  if (not isinstance(plan, Virtual) or not plan.recheck or len(boxes) != n or len(decisions) != 2 * n - 1 or
      travel.shape != (10 * (n - 1) + 1,) or not np.isfinite(travel).all() or (travel < 0.).any() or
      not 0. <= end_s <= (n - 1) / 10. + 1e-9):
    raise ValueError("Invalid delayed recheck trace")

  ordinary: tuple[Box, ...] = ()
  selected: tuple[Box, ...] = ()
  tagged = []
  for tick, decision in enumerate(decisions):
    frame = tick // 2
    x = travel[5 * tick]
    if tick % 2 == 0:
      row = boxes[frame]
      if (any(b.received != frame or frame < LAG for b in row) or
          sorted(b.depth for b in row) != sorted(plan.depths[frame])):
        raise ValueError(f"Boxes do not match receipt frame {frame}")
      fresh = tuple(b for b in row if 0. < b.depth - x <= 35.)
      if fresh:
        ordinary = fresh
      elif ordinary:
        stationary = x == travel[10 * (frame - 1)] and any(b.bound > x for b in ordinary)
        lifetime = plan.stopped_hold if stationary and plan.stopped_hold is not None else plan.hold
        if frame - ordinary[0].received > lifetime:
          ordinary = ()

      # An ordinary row blocks fallback even if the bumper has passed its last line.
      # Search the original receipts directly. Never extend or refresh a deferred row.
      selected = ordinary
      if not ordinary:
        for origin in range(frame - 1, max(-1, frame - plan.hold - 1), -1):
          at_receipt = travel[10 * origin]
          selected = tuple(b for b in boxes[origin] if b.depth - at_receipt > 35. and 0. < b.depth - x <= 35.)
          if selected:
            break

    bounds = tuple(sorted({b.bound for b in selected}))
    line = next((v for v in bounds if v > x), None)
    if decision.candidates != bounds or decision.line != line:
      raise ValueError(f"Unexplained delayed replay input at tick {tick}")
    if tick / 20. > end_s + 1e-10:
      continue
    chosen = tuple(b for b in selected if b.bound == line)
    loss = None
    if not chosen and tagged and tagged[-1].chosen:
      prior = tagged[-1].chosen[0]  # Ties always come from the same receipt and depth.
      if selected:
        loss = "passed" if prior.received == selected[0].received else "replaced"
      else:
        loss = "passed" if frame - prior.received <= plan.hold and prior.depth <= x else "expired"
    tagged.append(Tick(selected, chosen, loss))
  return tagged
