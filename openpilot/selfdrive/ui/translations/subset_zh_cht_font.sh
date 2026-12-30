#!/usr/bin/env bash
set -euo pipefail

# Rebuilds the Traditional Chinese UI font, so that it has every character app_zh-CHT.po uses
# and the characters of Big5, which names in Chinese are made of: a road, a Wi-Fi network.
# The UI draws a character that is missing from the font as "?".
#
# usage: subset_zh_cht_font.sh <full Noto Sans CJK TC Regular>
#   the full font is NotoSansCJKtc-Regular.otf from https://github.com/notofonts/noto-cjk,
#   or NotoSansCJK-Regular.ttc from the fonts-noto-cjk package of Debian and Ubuntu

DIR="$(cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null && pwd)"
ROOT="$(cd "$DIR/../../../.." >/dev/null && pwd)"
SRC="$1"
OUT="$ROOT/openpilot/selfdrive/assets/fonts/NotoSansCJKtc-Regular.otf"

TEXT="$(mktemp)"
trap 'rm -f "$TEXT"' EXIT

# everything GuiApplication.fallback_font() asks this font for: printable ASCII, EXTRA_FONT_CHARS, the translation file
{
  # shellcheck disable=SC2059
  printf "$(printf '\\%03o' {32..126})"
  grep '^EXTRA_FONT_CHARS = ' "$ROOT/openpilot/system/ui/lib/application.py"
  cat "$DIR/app_zh-CHT.po"
  # GuiApplication.names_font() draws a name from this font: all of Big5, its symbols included
  python3 -c '
import sys
for hi in range(0xA1, 0xFA):
  for lo in (*range(0x40, 0x7F), *range(0xA1, 0xFF)):
    try:
      sys.stdout.write(bytes((hi, lo)).decode("big5"))
    except UnicodeDecodeError:
      pass
'
} > "$TEXT"

ARGS=()
if [[ "$SRC" == *.ttc ]]; then
  ARGS+=(--font-number=3)  # the collection holds JP, KR, SC, TC, HK in this order
fi

# raylib reads the outlines and the character map only, so the layout tables are left out
# also CJK punctuation, kana and the fullwidth forms
uvx --from fonttools pyftsubset "$SRC" "${ARGS[@]}" --text-file="$TEXT" --unicodes="U+3000-30FF,U+FF00-FFEF" --output-file="$OUT" \
  --drop-tables+=GSUB,GPOS,BASE,VORG,vhea,vmtx --name-IDs='*' --name-languages='*' --notdef-outline --no-hinting

echo "wrote $OUT ($(($(stat -c %s "$OUT") / 1024)) KB)"
