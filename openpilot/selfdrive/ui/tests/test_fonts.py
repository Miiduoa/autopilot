import struct
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.translations.potools import parse_po
from openpilot.system.ui.lib import application
from openpilot.system.ui.lib.application import FONT_DIR, MAX_NAMES_CHARS, NAMES_FONT, NOTO_FONTS, FontWeight, font_fallback, gui_app
from openpilot.system.ui.lib.multilang import TRANSLATIONS_DIR, multilang


def font_chars(font_path: Path) -> set[str]:
  """The characters a font has a glyph for, read from the format 4 subtable of its cmap table."""
  data = font_path.read_bytes()
  num_tables, = struct.unpack_from(">H", data, 4)
  tables = {data[12 + 16 * i:16 + 16 * i]: struct.unpack_from(">I", data, 20 + 16 * i)[0] for i in range(num_tables)}
  cmap = tables[b"cmap"]
  num_subtables, = struct.unpack_from(">H", data, cmap + 2)
  subtables = [cmap + struct.unpack_from(">I", data, cmap + 8 + 8 * i)[0] for i in range(num_subtables)]
  sub = next(s for s in subtables if struct.unpack_from(">H", data, s)[0] == 4)

  seg_count = struct.unpack_from(">H", data, sub + 6)[0] // 2
  ends = struct.unpack_from(f">{seg_count}H", data, sub + 14)
  starts = struct.unpack_from(f">{seg_count}H", data, sub + 16 + 2 * seg_count)
  deltas = struct.unpack_from(f">{seg_count}H", data, sub + 16 + 4 * seg_count)
  offsets_at = sub + 16 + 6 * seg_count
  offsets = struct.unpack_from(f">{seg_count}H", data, offsets_at)

  chars = set()
  for i in range(seg_count):
    for code in range(starts[i], ends[i] + 1):
      glyph = code
      if offsets[i]:
        glyph, = struct.unpack_from(">H", data, offsets_at + 2 * i + offsets[i] + 2 * (code - starts[i]))
        if glyph == 0:
          continue
      if (glyph + deltas[i]) & 0xFFFF:
        chars.add(chr(code))
  return chars


class TestFonts(OpenpilotTestCase):
  @parameterized.expand(sorted(NOTO_FONTS.items()))
  def test_fallback_font_has_the_translation_characters(self, language: str, font: str):
    # the UI draws a character that the font lacks as "?"
    _, entries = parse_po(Path(str(TRANSLATIONS_DIR)) / f"app_{language}.po")
    used = set()
    for entry in entries:
      used.update(entry.msgstr, *entry.msgstr_plural.values())

    missing = {c for c in used if c.isprintable()} - font_chars(Path(str(FONT_DIR)) / font)
    assert not missing, f"{font} lacks {len(missing)} characters of app_{language}.po: {''.join(sorted(missing))}"

  def test_names_font_has_big5(self):
    # a name in Chinese is drawn from this font: every Chinese character of Big5, both levels
    chars = font_chars(Path(str(FONT_DIR)) / NAMES_FONT)
    big5 = set()
    for high in range(0xA4, 0xFA):
      for low in (*range(0x40, 0x7F), *range(0xA1, 0xFF)):
        try:
          big5.add(bytes((high, low)).decode("big5"))
        except UnicodeDecodeError:
          pass
    big5 = {c for c in big5 if "\u4e00" <= c <= "\u9fff"}
    assert len(big5) > 13000
    assert not big5 - chars, "".join(sorted(big5 - chars))
    assert not set("忠孝東路四段、汐止、艋舺、芎林（一）") - chars


def _font(texture_id: int):
  return SimpleNamespace(texture=SimpleNamespace(id=texture_id))


class TestNamesFont(OpenpilotTestCase):
  """Text that is not part of the UI, e.g. the name of a road: its Chinese characters are loaded when it is drawn."""

  def setUp(self):
    super().setUp()
    self.inter, self.unifont, self.noto = _font(1), _font(2), _font(3)
    self.loaded: list[str] = []

    def load_font_ex(_path, _size, codepoints, _count):
      self.loaded.append("".join(map(chr, codepoints)))
      return _font(100 + len(self.loaded))

    fake_rl = SimpleNamespace(load_font_ex=load_font_ex, unload_font=lambda font: None, set_texture_filter=lambda *args: None,
                              TextureFilter=application.rl.TextureFilter)
    ascii_chars = set(map(chr, range(32, 127)))
    for patcher in (
      mock.patch.object(application, "rl", fake_rl),
      mock.patch.object(gui_app, "_fonts", {FontWeight.NORMAL: self.inter, FontWeight.UNIFONT: self.unifont}),
      mock.patch.object(gui_app, "_font_chars", ascii_chars | set("çé")),
      mock.patch.object(gui_app, "_unifont_chars", ascii_chars | set("中文（繁體）简体한국어")),
      mock.patch.object(gui_app, "_fallback_fonts", {"zh-CHT": self.noto}),
      mock.patch.object(gui_app, "_fallback_chars", {"zh-CHT": ascii_chars | set("設定路四段")}),
      mock.patch.object(gui_app, "_names_font", None),
      mock.patch.object(gui_app, "_names_chars", set()),
      mock.patch.object(gui_app, "_names_texts", {}),
      mock.patch.object(gui_app, "_names_language", ""),
      mock.patch.object(multilang, "_language", "en"),
    ):
      patcher.start()
      self.addCleanup(patcher.stop)

  def test_text_of_the_ui_keeps_its_font(self):
    for text in ("", "Speed 66", "Français"):
      assert font_fallback(self.inter, text) is self.inter
    multilang._language = "zh-CHT"
    for text in ("", "Speed 66", "設定", "四段"):
      assert font_fallback(self.inter, text) is self.noto
    assert not self.loaded

  def test_name_in_chinese(self):
    for language, usual in (("en", self.inter), ("zh-CHT", self.noto)):
      multilang._language = language
      gui_app._names_font, gui_app._names_chars = None, set()
      self.loaded.clear()
      font = font_fallback(self.inter, "忠孝東路四段")
      assert font not in (self.inter, self.noto)
      assert self.loaded[-1] == "".join(sorted("忠孝東路四段"))
      # the name again and a part of it, as when it is cut to fit: the same font, not loaded again
      assert font_fallback(self.inter, "忠孝東路四段") is font
      assert font_fallback(self.inter, "忠孝東…".rstrip("…")) is font
      assert len(self.loaded) == 1
      # a text without such a character is not drawn from it, also when the font has its characters
      assert font_fallback(self.inter, "Speed") is usual
      # another name: one font with the characters of both
      other = font_fallback(self.inter, "中山北路 2 段")
      assert set(self.loaded[-1]) == set("忠孝東路四段中山北路 2 段")
      assert font_fallback(self.inter, "忠孝東路四段") is other
      assert len(self.loaded) == 2

  def test_language_names_keep_the_bitmap_font(self):
    # the list of languages: every name in its own script, also when the UI is in a language with a font of its own
    for language in ("en", "zh-CHT"):
      multilang._language = language
      for name in ("中文（繁體）", "中文（简体）", "한국어"):
        assert font_fallback(self.unifont, name) is self.unifont
    assert font_fallback(self.unifont, "English") is self.noto
    # a text of the UI that is drawn with the weight of the bitmap font, which does not have its characters
    assert font_fallback(self.unifont, "設定") is self.noto
    assert not self.loaded

  def test_characters_are_dropped_when_there_are_many(self):
    names = ["".join(chr(0x4E00 + 10 * i + k) for k in range(10)) for i in range(MAX_NAMES_CHARS // 10 + 5)]
    for name in names:
      font_fallback(self.inter, name)
    assert len(self.loaded) == len(names)
    assert max(map(len, self.loaded)) <= MAX_NAMES_CHARS + 10
    assert len(self.loaded[-1]) < 50   # started over
    assert set(names[-1]) <= set(self.loaded[-1])
