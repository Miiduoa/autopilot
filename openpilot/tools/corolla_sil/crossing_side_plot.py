"""Render the onset grid from its checked-in table, without runtime or vehicle dependencies."""
import argparse
import csv
from itertools import groupby, product
from pathlib import Path

RULES = ("watch", "wait", "scan", "both", "buffer")
INK = "#162c43"
COLORS = {"F": "#b63543", "L": "#f2a441", "P": "#1b817c", "S": "#dbe4ee"}


def svg(rows):
  lookup = {(r["plant"], int(r["delay"]), r["scene"], r["rule"]): r for r in rows}
  if len(rows) != 40 or len(lookup) != 40:
    raise ValueError("Expected one row per control")
  result = ['<svg xmlns="http://www.w3.org/2000/svg" width="1320" height="950" viewBox="0 0 1320 950">',
            '<title>從第八秒到第十三秒折返的兩千零四十組模擬</title>',
            '<desc>紅色為車頭碰撞，橘色為側面接觸。延後起步能避開部分原有碰撞，也會新增碰撞。</desc>',
            '<rect width="1320" height="950" fill="white"/>',
            '<g font-family="Noto Sans CJK TC, PingFang TC, Microsoft JhengHei, sans-serif" fill="#162c43">']

  def label(x, y, content, size=16, anchor="start", weight=400):
    result.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{content}</text>')

  def fill(x, y, w, h, color):
    result.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

  label(34, 51, "多等一秒再放行，哪些折返時間仍會發生碰撞？", 32, weight=700)
  label(34, 88, "每格改變折返時間 0.1 秒。相同輸入共用車輛軌跡，各格計至首次接觸或第 15 秒。", 18)
  for i, (code, title) in enumerate(zip(COLORS, ("車頭接觸", "車側接觸", "車尾通過", "最後停住"), strict=True)):
    fill(35+i*158, 111, 24, 17, COLORS[code])
    label(68+i*158, 126, title)
  fill(694, 116, 35, 4, INK)
  label(740, 126, "車側接觸中，最早可收到折返訊號時車頭已到線或過線")
  label(34, 173, "折返起點與延遲", 17, weight=700)
  for column, (plant, name) in enumerate((("nominal", "一般模型"), ("slow", "慢反應模型"))):
    x = 205+column*565
    label(x+255, 173, name+"　／　折返時刻（秒）", 18, "middle", 700)
    for group, (scene, delay) in enumerate(product(("linger", "distant"), (2, 5))):
      top = 211+group*171
      if not column:
        width = "2.4" if scene == "linger" else "3.6"
        label(34, top-7, f"{width} m　·　{delay/10:.1f} s", 17, weight=700)
      for j, rule in enumerate(RULES):
        y = top+j*25
        if not column:
          label(34, y+16, rule, 16)
          label(180, y+16, ("原相機", "多等一秒", "加測距", "等候加測距", "加寬測距")[j], 15, "end")
        row = lookup[plant, delay, scene, rule]
        for field in ("outcomes", "reasons"):
          offset = x
          if len(row[field]) != 51:
            raise ValueError("Incomplete onset grid")
          for symbol, cells in groupby(row[field]):
            length = len(list(cells))*10
            if field == "outcomes":
              fill(offset, y, length, 20, COLORS[symbol])
            elif symbol == "l":
              fill(offset, y+16, length, 4, INK)
            offset += length
      for k in range(11):
        label(x+5+50*k, top-7, f"{8+.5*k:.1f}", 14, "middle")
      # Marks every 0.1 s, emphasising half-second intervals.
      for step in (10, 50):
        path = "".join(f"M{a} {top}v120" for a in range(x, x+511, step))
        alpha = ".26" if step == 10 else ".5"
        result.append(f'<path d="{path}" stroke="white" stroke-opacity="{alpha}"/>')
  fill(34, 872, 1246, 2, "#dbe4ee")
  label(34, 907, "「加寬測距」在 2.4 m 處持續停車，即使行人不折返亦不通過。在 3.6 m 處仍有碰撞。", 18, weight=700)
  label(34, 934, "合成場景，假設有額外的車角測距、已知停讓線和準確車身位移。未驗證 C3X、加裝 ACC 或道路安全。", 15)
  return "\n".join([*result, "</g>", "</svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("table", type=Path)
  parser.add_argument("figure", type=Path)
  args = parser.parse_args()
  with args.table.open(encoding="utf-8", newline="") as stream:
    args.figure.write_text(svg(list(csv.DictReader(stream))), encoding="utf-8")


if __name__ == "__main__":
  main()
