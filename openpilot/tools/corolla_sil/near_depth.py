"""Test the sensitivity of the fixed-depth check to recorded camera range, in desktop replay only."""
from dataclasses import replace

import numpy as np

from openpilot.tools.corolla_sil import factor_plane

LIMITS = (15, 20, 25)  # m along the recording camera's forward axis at capture


def restore(check: factor_plane.Support, depth: np.ndarray, limit: int) -> factor_plane.Support:
  """Keep every baseline alert and restore disputed extensions based on the current measurement alone."""
  if type(limit) is not int or limit not in LIMITS:
    raise ValueError("Unknown distance setting")
  pred = check.reference
  masks = (pred.original, check.selected, pred.proposed)
  if (depth.ndim != 1 or not np.isfinite(depth).all() or np.any(depth <= 0.)
      or any(m.dtype != bool or m.shape != depth.shape for m in masks)
      or np.any(pred.original & ~check.selected) or np.any(check.selected & ~pred.proposed)):
    raise ValueError("Invalid capture depths or inconsistent eligibility")
  return replace(check, selected=check.selected | (pred.proposed & (depth <= limit)))


def predict(captures, motion, p2, start=None, *, limit: int) -> factor_plane.Support:
  check = factor_plane.predict(captures, motion, p2, start)
  return restore(check, captures[:, 4], limit)
