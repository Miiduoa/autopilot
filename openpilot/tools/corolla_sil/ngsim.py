"""Offline US-101 southbound trajectories, 07:50 to 08:05, June 15, 2005.

USDOT FHWA, Next Generation Simulation (NGSIM) Vehicle Trajectories and
Supporting Data (2016), https://doi.org/10.21949/1504477.
"""
import io
from pathlib import Path

import numpy as np

from openpilot.tools.corolla_sil.pedestrian_eval import verified

# US-101-LosAngeles-CA.zip -> us-101-vehicle-trajectory-data.zip -> trajectories-0750am-0805am.txt
US101_SHA = "6676066e5b3e7249b7b003a906b28585202623f5d274938b579b4b836f0668c8"
_EXPECTED = (1_180_598, 2169)  # rows, vehicles
_FRAME_ZERO_MS = 1_118_846_978_900


def load(path: Path) -> np.ndarray:
  """Return all 18 original columns in vehicle ID, frame order.

  ID, frame, track length, epoch ms, local X/Y, global X/Y, vehicle length,
  width, class, speed, acceleration, lane, preceding ID, following ID,
  space headway, time headway. Local X increases rightward, Y downstream.
  Positions refer to the front center. Distances are in feet, speeds in ft/s.
  """
  rows = np.loadtxt(io.BytesIO(verified(path, US101_SHA)), dtype=np.float64, ndmin=2, comments=None)
  count, vehicles = _EXPECTED
  if rows.shape != (count, 18) or not np.isfinite(rows).all():
    raise ValueError("Malformed NGSIM trajectories")
  for column in (0, 1, 2, 10, 13, 14, 15):
    values = rows[:, column]
    if np.any(values < 0) or not np.array_equal(values, np.trunc(values)):
      raise ValueError("Invalid NGSIM integer field")
  if (np.any(rows[:, 0] == 0) or np.any(rows[:, 8:10] <= 0) or np.any(rows[:, 11] < 0) or
      np.any((rows[:, 10] < 1) | (rows[:, 10] > 3)) or np.any((rows[:, 13] < 1) | (rows[:, 13] > 8))):
    raise ValueError("Invalid NGSIM vehicle or lane")
  if not np.array_equal(rows[:, 3], _FRAME_ZERO_MS + 100 * rows[:, 1]):
    raise ValueError("Inconsistent NGSIM frame timestamps")

  # The source is already sorted. Avoid copying the whole array in that case.
  order = np.lexsort((rows[:, 1], rows[:, 0]))
  if not np.array_equal(order, np.arange(count)):
    rows = rows[order]
  same = np.diff(rows[:, 0]) == 0
  starts = np.r_[0, np.flatnonzero(~same) + 1]
  if (len(starts) != vehicles or not np.array_equal(rows[starts, 2], np.diff(np.r_[starts, count])) or
      np.any(same & (np.diff(rows[:, 1]) != 1))):
    raise ValueError("Duplicate or incomplete NGSIM track")
  for column in (2, 8, 9, 10):
    if np.any(same & (np.diff(rows[:, column]) != 0)):
      raise ValueError("Inconsistent NGSIM vehicle metadata")
  return rows
