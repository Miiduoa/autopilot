import itertools
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import raylib_nb as rl

from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.translations.potools import parse_po
from openpilot.system.ui.lib import wrap_text as wrap_text_module
from openpilot.system.ui.lib.multilang import TRANSLATIONS_DIR
from openpilot.system.ui.lib.wrap_text import _NO_LINE_END, _NO_LINE_START, split_word, wrap_text

FONT: Any = SimpleNamespace(texture=SimpleNamespace(id=1))   # stands for a font: the widths are made up below
FONT_SIZE = 40
WIDTHS = (300, 640, 1000, 1700)


def _measure(_font, text, font_size, _spacing=0):
  """Chinese characters are as wide as they are tall, the others half of that."""
  return rl.Vector2(sum(font_size if ord(c) >= 0x2E80 else font_size / 2 for c in text), font_size)


def _wrap_words(text: str, max_width: float) -> list[str]:
  """What wrap_text did before it knew about Chinese: a line ends at a space, or anywhere in a word that is too long."""
  lines: list[str] = []
  for paragraph in text.split("\n"):
    if not paragraph.strip():
      lines.append("")
      continue
    line: list[str] = []
    for word in paragraph.split():
      if _measure(None, word, FONT_SIZE).x > max_width:
        if line:
          lines.append(" ".join(line))
          line = []
        lines.extend(wrap_text_module._break_long_word(FONT, word, FONT_SIZE, max_width))
      elif _measure(None, " ".join(line + [word]), FONT_SIZE).x <= max_width:
        line.append(word)
      else:
        if line:
          lines.append(" ".join(line))
        line = [word]
    if line:
      lines.append(" ".join(line))
  return lines


def _texts(name: str, field: str) -> list[str]:
  _, entries = parse_po(Path(str(TRANSLATIONS_DIR)) / name)
  return [text for e in entries if (text := getattr(e, field))]


class TestWrapText(OpenpilotTestCase):
  def setUp(self):
    super().setUp()
    wrap_text_module._cache.clear()
    for patcher in (mock.patch.object(wrap_text_module, "measure_text_cached", side_effect=_measure),
                    mock.patch.object(wrap_text_module, "font_fallback", side_effect=lambda font: font)):
      patcher.start()
      self.addCleanup(patcher.stop)
    self.addCleanup(wrap_text_module._cache.clear)

  def test_text_with_spaces_between_words_wraps_as_before(self):
    texts = _texts("app.pot", "msgid") + _texts("app_de.po", "msgstr") + _texts("app_ko.po", "msgstr")
    self.assertGreater(len(texts), 1000)
    for text in texts:
      for width in WIDTHS:
        with self.subTest(text=text, width=width):
          self.assertEqual(wrap_text(FONT, text, FONT_SIZE, width), _wrap_words(text, width))

  def test_split_word(self):
    self.assertEqual(split_word("sunnypilot"), ["sunnypilot"])
    self.assertEqual(split_word("Français"), ["Français"])
    self.assertEqual(split_word("안녕하세요"), ["안녕하세요"])
    self.assertEqual(split_word("駕駛輔助。"), ["駕", "駛", "輔", "助。"])
    self.assertEqual(split_word("「標準」相同，"), ["「標", "準」", "相", "同，"])
    self.assertEqual(split_word("（connect.comma.ai）配對"), ["（connect.comma.ai）", "配", "對"])
    self.assertEqual(split_word("50％以上"), ["50％", "以", "上"])
    self.assertEqual(split_word("カメラ"), ["カ", "メ", "ラ"])
    self.assertEqual(split_word("ショート"), ["ショー", "ト"])

  def test_chinese_fills_the_line(self):
    text = "使用 sunnypilot 系統提供主動式定速巡航與車道維持的駕駛輔助。使用此功能時，您必須隨時保持專注。"
    lines = wrap_text(FONT, text, FONT_SIZE, 1000)
    self.assertEqual(lines, ["使用 sunnypilot 系統提供主動式定速巡航與車道維持的",
                             "駕駛輔助。使用此功能時，您必須隨時保持專注。"])
    # a word in Latin letters stays whole
    self.assertEqual(wrap_text(FONT, text, FONT_SIZE, 280)[:2], ["使用", "sunnypilot 系"])

  def test_chinese_and_japanese_translations(self):
    for name in ("app_zh-CHT.po", "app_zh-CHS.po", "app_ja.po"):
      for text in _texts(name, "msgstr"):
        for width in WIDTHS:
          with self.subTest(name=name, text=text, width=width):
            lines = wrap_text(FONT, text, FONT_SIZE, width)
            self.assertEqual("".join("".join(lines).split()), "".join(text.split()))  # nothing lost, nothing added
            for line in lines:
              self.assertLessEqual(_measure(None, line, FONT_SIZE).x, width)
              if line:
                self.assertNotIn(line[-1], _NO_LINE_END)
            # no line starts with a closing mark, unless it was written after a space
            # or the line is too narrow for a word in Latin letters, which is then cut anywhere
            if all(_measure(None, piece, FONT_SIZE).x <= width for word in text.split() for piece in split_word(word)):
              for previous, line in itertools.pairwise(lines):
                if line and line[0] in _NO_LINE_START:
                  self.assertTrue(previous + " " + line in " ".join(text.split()), (previous, line))
