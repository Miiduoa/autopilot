"""Post-hoc timing budgets for distinguishing motion from false observations. No vehicle input."""
import numpy as np

from openpilot.tools.corolla_sil import crossing_pace_envelope as bounds
from openpilot.tools.corolla_sil import crossing_pace_window as window, moving_replay as replay


def limits(result, plant, edge, request, entry):
  """Use only the approach state up to first possible physical effect."""
  effect = window.first_effect(result, plant, request)
  if not request <= effect <= entry < len(result.t):
    raise ValueError("Time outside observed approach")
  speed, accel, x = (float(result.cols[key][effect]) for key in ("v_true", "a_true", "x"))
  lo, hi = bounds.distances(replay.PLANTS[plant], speed, accel, entry-effect, len(result.t)-1-effect)
  room = edge-x
  return effect, room-lo, hi-room-5.23


def audit(pair, key, settings):
  """Hold the margin trajectory through the selected deadline. Count each deadline independently."""
  plant, delay = pair
  cm, tag, start, kind = key
  if kind not in ("walk", "run"):
    raise ValueError("Expected continuous lateral motion")
  before, confirmed = settings[1][0], settings[4][0]
  at = 10*(start+delay+1)
  entry = 10*(start+(24 if kind == "walk" else 12))
  row = {"plant": plant, "delay": delay, "cm": cm, "group": tag, "start": start/10., "kind": kind, "receipt_s": at/100.}
  for i in range(5):
    effect, stop, tail = limits(before, plant, 18.+cm/100., at+10*i, entry)
    if i == 1:
      # The confirmed forecast cannot have changed the vehicle any earlier.
      for col in ("x", "v_true", "a_true"):
        np.testing.assert_array_equal(before.cols[col][:effect+1], confirmed.cols[col][:effect+1])
    row.update({f"effect{i}": effect/100., f"stop{i}": stop, f"tail{i}": tail, f"lag{i}": int(max(stop, tail) < -1e-8)})
  return row
