"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import re
from functools import lru_cache

from openpilot.system.ui.lib.multilang import multilang, tr, tr_noop

# selfdrived and the other processes write the texts of their alerts in English, the UI looks up their translation.
# The texts without a value are found in the source by update_translations.py. These hold a value:
# what is sent as a pattern, and the text to translate with {} for the value.
_PATTERNS = [(re.compile(pattern), text) for pattern, text in (
  (r"Drive above (.+) to engage", tr_noop("Drive above {} to engage")),
  (r"Steer Assist Unavailable Below (.+)", tr_noop("Steer Assist Unavailable Below {}")),
  (r"Calibrating: (\d+)%", tr_noop("Calibrating: {}%")),
  (r"Recalibrating: (\d+)%", tr_noop("Recalibrating: {}%")),
  (r"Drive Above (.+)", tr_noop("Drive Above {}")),
  (r"(\d+)% full", tr_noop("{}% full")),
  (r"([\d.]+)% used", tr_noop("{}% used")),
  (r"([\d.]+)% frames dropped", tr_noop("{}% frames dropped")),
  (r"Speed Error: (.+) m/s", tr_noop("Speed Error: {} m/s")),
  (r"Driving Personality: (.+)", tr_noop("Driving Personality: {}")),
  (r"(1) minute Left", tr_noop("{} minute Left")),
  (r"(\d+) minutes Left", tr_noop("{} minutes Left")),
  (r"(1) hour", tr_noop("{} hour")),
  (r"(\d+) hours", tr_noop("{} hours")),
  (r"Remount Device \(Pitch: (.+)°, Yaw: (.+)°\)", tr_noop("Remount Device (Pitch: {}°, Yaw: {}°)")),
  (r"Angle offset too high \(Offset: (.+)°\)", tr_noop("Angle offset too high (Offset: {}°)")),
  (r"Steering rack geometry may be off \(Ratio: (.+)\)", tr_noop("Steering rack geometry may be off (Ratio: {})")),
  (r"Check tires, pressure, or alignment \(Factor: (.+)\)", tr_noop("Check tires, pressure, or alignment (Factor: {})")),
  (r"Gas: (-?\d+)%, Steer: (-?\d+)%", tr_noop("Gas: {}%, Steer: {}%")),
  (r"Adjusting to (\d+ \S+) speed limit", tr_noop("Adjusting to {} speed limit")),
  (r"Speed Limit Assist: set to (\d+ \S+) to engage", tr_noop("Speed Limit Assist: set to {} to engage")),
)]

# texts that the search in the source does not find: they are not written where an alert is made
tr_noop("Enable Adaptive Cruise to Engage")
tr_noop("Enable Main Switch to Engage")
tr_noop("Steering misalignment detected")
tr_noop("Steer ratio mismatch")
tr_noop("Abnormal tire stiffness")
tr_noop("Toggle stock LKAS on or off to engage")
tr_noop("Switch to Traffic-Aware Cruise Control to engage")
tr_noop("Enable your car's LKAS to engage")
tr_noop("Disable your car's stock LKAS to engage")
tr_noop("longitudinal")
tr_noop("lateral")


@lru_cache(maxsize=512)
def _translate(language: str, text: str) -> str:
  translated = tr(text)
  if translated != text:
    return translated
  for pattern, template in _PATTERNS:
    match = pattern.fullmatch(text)
    if match:
      # the value can be a word itself, e.g. the driving personality
      return tr(template).format(*(tr(value) for value in match.groups()))
  return text


def translate_alert_text(text: str) -> str:
  """An alert text of selfdrived in the language of the UI. A text without translation stays as it is."""
  language = multilang.language
  if not text or language == "en":
    return text
  return _translate(language, text)
