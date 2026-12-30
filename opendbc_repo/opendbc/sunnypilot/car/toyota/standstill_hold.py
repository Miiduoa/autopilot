"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math

from opendbc.car import ACCELERATION_DUE_TO_GRAVITY, DT_CTRL

# openpilot holds a stopped car with stopAccel (-2.0 m/s^2), and that request has to unwind at the PCM rate limit
# for half a second before the car can launch.
#
# While openpilot is in control, the Toyota camera keeps computing an ACC_CONTROL of its own that does not reach
# the PCM. When that one wants a stopped car to stay put it asks for -0.4 m/s^2 (8 gasoline TSS2 Corollas, 2.8 min).
# So a light request is what Toyota's ACC holds with, but the logs do not show a car being held that way, and it
# has not been tried in a car. Hence the grade limit and the fallback to the full request below.
HOLD_ACCEL = -0.5        # m/s^2, request while holding a settled car
SETTLE_TIME = 1.0        # s, the car has to be standing this long before the request is relaxed
MAX_GRADE_ACCEL = 0.5    # m/s^2 (about a 5 % grade), steeper than this the full request is kept
ACC_DT = DT_CTRL * 3     # ACC_CONTROL is sent every third frame


class StandstillHold:
  """Decides when a stopped car may be held with the light request instead of the full stopping request."""

  def __init__(self):
    self.frames = 0
    self.slipped = False

  @property
  def relaxed(self) -> bool:
    return self.frames * ACC_DT > SETTLE_TIME

  def update(self, stopping: bool, standstill: bool, long_active: bool, pitch: float) -> bool:
    """Call once per ACC_CONTROL frame. Returns True when the light hold request may be used."""
    if not (stopping and long_active):
      self.frames = 0
      self.slipped = False
      return False

    if not standstill:
      # the wheels turned while we were holding lightly, keep the full request until the next launch
      if self.relaxed:
        self.slipped = True
      self.frames = 0
      return False

    on_grade = abs(math.sin(pitch)) * ACCELERATION_DUE_TO_GRAVITY > MAX_GRADE_ACCEL
    if self.slipped or on_grade:
      self.frames = 0
      return False

    self.frames += 1
    return self.relaxed

  def apply(self, accel: float) -> float:
    """relaxes the stopping request to the light hold request"""
    return max(accel, HOLD_ACCEL) if self.relaxed else accel

  def limit(self, pcm_accel_cmd: float) -> float:
    """keeps the PCM compensation from easing the request further than the light hold"""
    return min(pcm_accel_cmd, HOLD_ACCEL) if self.relaxed else pcm_accel_cmd
