import raylib_nb as rl
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.lib.application import font_fallback

# Chinese and Japanese are written without spaces: a line may end after any character of these ranges.
# Hangul is not here, Korean keeps its words whole.
_CJK_RANGES = (
  (0x2E80, 0x312F),    # radicals, CJK punctuation, kana, bopomofo
  (0x3190, 0x4DBF),    # kanbun ... CJK extension A
  (0x4E00, 0x9FFF),    # CJK unified ideographs
  (0xF900, 0xFAFF),    # compatibility ideographs
  (0xFE30, 0xFE4F),    # compatibility forms
  (0xFF00, 0xFF60),    # fullwidth forms
  (0xFFE0, 0xFFE6),    # fullwidth signs
  (0x20000, 0x3FFFF),  # CJK extensions B and later
)
# no line starts with one of these, and none ends with one of those
_NO_LINE_START = frozenset("!%),.:;?]}°·’”…‰′″、。〃々〉》」』】〕〗〞ぁぃぅぇぉっゃゅょゎゝゞァィゥェォッャュョヮ・ーヽヾ！％），．：；？］｝～")
_NO_LINE_END = frozenset("([{‘“〈《「『【〔〖〝（［｛")


def is_cjk(char: str) -> bool:
  code = ord(char)
  return code >= 0x2E80 and any(lo <= code <= hi for lo, hi in _CJK_RANGES)


def split_word(word: str) -> list[str]:
  """The pieces of a word (text without whitespace) between which a line may end.

  A word in a script that separates its words with spaces is one piece.
  """
  if word.isascii():
    return [word]

  pieces = []
  start = 0
  for i in range(1, len(word)):
    before, after = word[i - 1], word[i]
    if (is_cjk(before) or is_cjk(after)) and after not in _NO_LINE_START and before not in _NO_LINE_END:
      pieces.append(word[start:i])
      start = i
  pieces.append(word[start:])
  return pieces


def _break_long_word(font: rl.Font, word: str, font_size: int, max_width: float, spacing: float = 0) -> list[str]:
  if not word:
    return []

  parts = []
  remaining = word

  while remaining:
    if measure_text_cached(font, remaining, font_size, spacing).x <= max_width:
      parts.append(remaining)
      break

    # Binary search for the longest substring that fits
    left, right = 1, len(remaining)
    best_fit = 1

    while left <= right:
      mid = (left + right) // 2
      substring = remaining[:mid]
      width = measure_text_cached(font, substring, font_size, spacing).x

      if width <= max_width:
        best_fit = mid
        left = mid + 1
      else:
        right = mid - 1

    # Add the part that fits
    parts.append(remaining[:best_fit])
    remaining = remaining[best_fit:]

  return parts


_cache: dict[int, list[str]] = {}


def wrap_text(font: rl.Font, text: str, font_size: int, max_width: float, spacing: float = 0) -> list[str]:
  font = font_fallback(font)
  spacing = round(spacing, 4)
  key = hash((font.texture.id, text, font_size, max_width, spacing))
  if key in _cache:
    return _cache[key]

  if not text or max_width <= 0:
    return []

  # Split text by newlines first to preserve explicit line breaks
  paragraphs = text.split('\n')
  all_lines: list[str] = []

  for paragraph in paragraphs:
    # Handle empty paragraphs (preserve empty lines)
    if not paragraph.strip():
      all_lines.append("")
      continue

    # Process each paragraph separately
    words = paragraph.split()
    if not words:
      all_lines.append("")
      continue

    lines: list[str] = []
    current_line = ""

    for word in words:
      # there is a space before a word, and none between the pieces of one
      for i, piece in enumerate(split_word(word)):
        piece_width = measure_text_cached(font, piece, font_size, spacing).x

        # Check if piece alone exceeds max width (need to break it)
        if piece_width > max_width:
          # Finish current line if it has content
          if current_line:
            lines.append(current_line)
            current_line = ""

          # Break the long word into parts
          lines.extend(_break_long_word(font, piece, font_size, max_width, spacing))
          continue

        # Measure the actual joined string to get accurate width (accounts for kerning, etc.)
        test_line = current_line + (" " if i == 0 and current_line else "") + piece
        test_width = measure_text_cached(font, test_line, font_size, spacing).x

        # Check if piece fits on current line
        if test_width <= max_width:
          current_line = test_line
        else:
          # Start new line with this piece
          if current_line:
            lines.append(current_line)
          current_line = piece

    # Add remaining words
    if current_line:
      lines.append(current_line)

    # Add all lines from this paragraph
    all_lines.extend(lines)

  _cache[key] = all_lines
  return all_lines
