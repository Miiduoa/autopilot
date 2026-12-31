"""Desktop-only comparison of independently expiring pedestrian stop lines.

No detector IDs or labels enter selection. Keep both original 10 Hz receipt
histories unmodified and compare only forward bounds at every 20 Hz tick.
"""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import moving_recheck, moving_replay
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual

POLICIES = ("restore", "nearest")


def ahead(lines: tuple[float, ...], x: float) -> float | None:
  return next((z for z in lines if z > x), None)


def prefer_original(policy: str, original: float | None, forecast: float | None) -> bool:
  if policy not in POLICIES:
    raise ValueError("Unknown stop-line policy")
  return original is not None and (forecast is None or (policy == "nearest" and original < forecast))


class Dual(Selection):
  """The input policy determines which complete set goes to the simulated controller."""

  def __init__(self, base: Virtual, expanded: Virtual, policy: str):
    if (policy not in POLICIES or not base.recheck or len(base) != len(expanded) or
        replace(base, depths=expanded.depths, reference=expanded.reference) != expanded):
      raise ValueError("Expected comparable delayed histories")
    super().__init__(expanded)
    self.original = Selection(base)
    self.policy = policy

  def at(self, tick: int, distance: float) -> tuple[float, ...]:
    first = self.original.at(tick, distance)
    second = super().at(tick, distance)
    if prefer_original(self.policy, ahead(first, distance), ahead(second, distance)):
      return first
    return second


def overlays(base: Virtual, expanded: Virtual, travel, decisions):
  """Reconstruct both isolated histories on the observed path and independently verify their expiry."""
  n = len(base)
  if len(expanded) != n or len(decisions) != 2*n-1 or travel.shape != (10*(n-1)+1,):
    raise ValueError("Missing bound or vehicle states")
  pairs = []
  for plan in (base, expanded):
    selector = Selection(plan)
    log = []
    for i, x in enumerate(travel[::5]):
      candidates = selector.at(i, x)
      front = min((z for z in candidates if z > x), default=None)
      log.append(moving_replay.Decision(candidates, front, 0., False))
    moving_recheck.audit(plan, travel, log, (n-1)/10.)
    pairs.append(log)
  return list(zip(*pairs, strict=True))


def choices(pairs, policy: str):
  """Audit implementation chooses from the two valid lines directly. A tie retains the new set."""
  if policy not in ("reference", *POLICIES):
    raise ValueError("Unknown stop-line audit")
  indices = []
  for old, new in pairs:
    use_old = False
    if policy != "reference" and old.line is not None:
      if new.line is None:
        use_old = True
      elif policy == "nearest":
        use_old = min((new, old), key=lambda row: row.line).line != new.line
    indices.append(0 if use_old else 1)
  return indices


def verify(pairs, decisions, policy: str):
  selected = choices(pairs, policy)
  for i, ((old, new), actual, index) in enumerate(zip(pairs, decisions, selected, strict=True)):
    expected = (old, new)[index]
    if actual.candidates != expected.candidates or actual.line != expected.line:
      raise ValueError(f"Candidate history mismatch at {i}")
  return selected


def interventions(pairs, policy: str) -> np.ndarray:
  """Changes compared to the unmodified expanded selection on this particular path."""
  return np.flatnonzero(np.asarray(choices(pairs, policy)) == 0)
