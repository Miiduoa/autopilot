import struct
from pathlib import Path

from openpilot.common.parameterized import parameterized
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.ui.translations.potools import parse_po
from openpilot.system.ui.lib.application import FONT_DIR, NOTO_FONTS
from openpilot.system.ui.lib.multilang import TRANSLATIONS_DIR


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
