"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import re
from pathlib import Path

from opendbc.car.structs import car
import openpilot.cereal.messaging as messaging
from openpilot.cereal.services import SERVICE_LIST
from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.alertmanager import OFFROAD_ALERTS
from openpilot.selfdrive.selfdrived.events import EVENTS, Alert
from openpilot.selfdrive.ui.sunnypilot.onroad.alert_text import translate_alert_text
from openpilot.selfdrive.ui.translations.potools import parse_po
from openpilot.sunnypilot.selfdrive.selfdrived.events import EVENTS_SP
from openpilot.system.ui.lib.multilang import TRANSLATIONS_DIR, multilang

# a text that is only a value: names of processes, cameras or sensors, a branch, a temperature
VALUE_RE = re.compile(r"[\w.-]+(, [\w.-]+)*|-?[\d.]+ °C")


def alert_texts() -> tuple[set[str], set[str]]:
  """The texts of all alerts: of those that are always the same, and of those that are made when they are shown."""
  sm = messaging.SubMaster(list(SERVICE_LIST.keys()))
  CP = car.CarParams.new_message(minSteerSpeed=8.0, minEnableSpeed=5.0)
  CS = car.CarState.new_message(vEgo=3.0)
  fixed, made = set(), set()
  for events in (EVENTS, EVENTS_SP):
    for types in events.values():
      for alert in types.values():
        if isinstance(alert, Alert):
          fixed.update((alert.alert_text_1, alert.alert_text_2))
          continue
        for metric in (True, False):
          for personality in ("relaxed", "standard", "aggressive"):
            a = alert(CP, CS, sm, metric, 30, personality)
            made.update((a.alert_text_1, a.alert_text_2))
  return fixed - {""}, made - {""}


class TestAlertText(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    self.addCleanup(multilang.change_language, multilang.language)
    multilang.change_language("zh-CHT")

  def test_english_stays(self):
    multilang.change_language("en")
    for text in ("", "TAKE CONTROL IMMEDIATELY", "Drive above 30 km/h to engage"):
      self.assertEqual(translate_alert_text(text), text)

  def test_text_without_translation_stays(self):
    for text in ("", "modeld, plannerd", "47 °C", "replay"):
      self.assertEqual(translate_alert_text(text), text)

  @parameterized.expand([
    ("TAKE CONTROL IMMEDIATELY", "請立刻接手控制"),
    ("Steer Left", "請向左輕轉方向盤"),
    ("Confirm Lane Change", "確認變換車道"),
    ("Reverse\nGear", "倒車檔"),
    # with a value, as selfdrived writes them
    ("Drive above 30 km/h to engage", "車速高於 30 km/h 才能啟動"),
    ("Steer Assist Unavailable Below 19 mph", "車速低於 19 mph 時無法輔助轉向"),
    ("Calibrating: 37%", "校正中：37%"),
    ("Recalibrating: 5%", "重新校正中：5%"),
    ("Drive Above 24 km/h", "請以高於 24 km/h 的車速行駛"),
    ("92% full", "已使用 92%"),
    ("87.5% used", "已使用 87.5%"),
    ("12.3% frames dropped", "掉幀 12.3%"),
    ("Driving Personality: Relaxed", "駕駛風格：從容"),
    ("1 minute Left", "剩餘 1 分鐘"),
    ("14 minutes Left", "剩餘 14 分鐘"),
    ("Speed Error: -1.2 m/s", "速度誤差：-1.2 m/s"),
    ("Remount Device (Pitch: -6.3°, Yaw: 0.4°)", "請重新安裝裝置（俯仰：-6.3°，偏擺：0.4°）"),
    ("Adjusting to 50 km/h speed limit", "正在調整至速限 50 km/h"),
    ("Speed Limit Assist: set to 130 km/h to engage", "速限輔助：請將設定速度調為 130 km/h 以啟動"),
    # what is put into an offroad alert
    ("5 hours", "5 小時"),
    ("longitudinal", "縱向"),
  ])
  def test_translation(self, text, expected):
    self.assertEqual(translate_alert_text(text), expected)

  def test_fixed_alert_texts_are_in_the_template(self):
    # what update_translations.py finds in the source against the alerts themselves
    _, entries = parse_po(Path(str(TRANSLATIONS_DIR)) / "app.pot")
    fixed, _ = alert_texts()
    assert len(fixed) > 100
    assert not fixed - {entry.msgid for entry in entries}

  def test_every_alert_is_translated(self):
    fixed, made = alert_texts()
    assert len(made) > 40
    for text in sorted(fixed | made):
      with self.subTest(text=text):
        if VALUE_RE.fullmatch(text):
          continue
        translated = translate_alert_text(text)
        self.assertNotEqual(translated, text)
        self.assertEqual(translated.count("\n"), min(text.count("\n"), translated.count("\n")))

  def test_offroad_alerts(self):
    for name, alert in OFFROAD_ALERTS.items():
      text = alert["text"]
      if text == "%1":
        continue
      with self.subTest(alert=name):
        translated = translate_alert_text(text)
        self.assertNotEqual(translated, text)
        self.assertEqual(translated.count("%1"), text.count("%1"))  # the place of the value
