"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
# m/s^2 Deceleration assumed when deciding how far ahead of a lower speed limit to start slowing down.
# The planner slows to a lower cruise speed at 0.5 m/s^2 (A_CRUISE_MIN), ramping in and out, so this has to be a little
# less than that for the car to be at the new limit when it gets there and not well past it.
LIMIT_ADAPT_ACC = -0.45
LIMIT_MAX_MAP_DATA_AGE = 10.  # s Maximum time to hold to map data, then consider it invalid inside limits controllers.

# Speed Limit Assist constants
PCM_LONG_REQUIRED_MAX_SET_SPEED = {
  True: (33.3333, 36.1111),  # km/h, (120, 130)
  False: (31.2928, 35.7632),  # mph, (70, 80)
}

CONFIRM_SPEED_THRESHOLD = {
  True: 80,   # km/h
  False: 50,  # mph
}
