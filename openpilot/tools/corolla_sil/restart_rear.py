"""Hypothetical following drivers after loss. Never feed this geometry into the controller."""
from itertools import product

import numpy as np

from openpilot.tools.corolla_sil import rebound_follow as rear


def follow(speed, wait, braking, initial):
  if not np.isfinite(initial) or initial < 0.:
    raise ValueError("Unknown rear approach")
  # At the chosen start instant the rear driver has not yet seen any difference.
  # Retain the initial speed through the response delay, then track the most recent delayed speed.
  steps = round(wait/rear.DT)
  history = np.array(speed, dtype=float, copy=True)
  if len(speed) <= steps:
    raise ValueError("Incomplete rear history")
  history[0] = initial
  target = rear.follow(history, wait, braking)
  if not np.all(target[:steps+1] == initial):
    raise ValueError("Response before the specified lag")
  if initial == speed[0] and not np.array_equal(target, rear.follow(speed, wait, braking)):
    raise ValueError("Inconsistent matched-speed reference")
  return target


def evaluate(t, trail, reference):
  if t.case.world != "roll8" or t.case.cut != 1400:
    raise ValueError("Expected the same loss instant")
  speed = trail[0][0].cols["v_true"][1400:]
  original = float(reference[0][0].cols["v_true"][1400])
  for wait, braking in product(rear.REACTIONS, rear.BRAKES):
    row = {"plant": t.vehicle, "profile": t.profile, "mode": t.mode, "reaction_s": wait, "brake": braking,
           "ego_mps": float(speed[0]), "original_mps": original}
    for label, initial in (("same", speed[0]), ("original", original)):
      follower = follow(speed, wait, braking, initial)
      gap = rear.measure(speed, follower, 1.)
      free = rear.measure(speed, follower, 1000.)
      if free["contact"] or (free["loss_m"] >= 1.-1e-12) != gap["contact"]:
        raise ValueError("Ambiguous follower contact")
      row.update({f"{label}_loss_m": free["loss_m"], f"{label}_contact_s": gap["contact_s"], f"{label}_kph": gap["closing_kph"]})
    yield row
