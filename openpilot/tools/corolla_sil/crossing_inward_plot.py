"""Render paired outcomes and the timing of the original near-side contacts, using only the released table."""
import argparse
from collections import Counter, defaultdict
import csv
from pathlib import Path

MODES = ("spread", "zone", "pulse", "guard")
TITLES = ("原雙源", "整段加寬", "短暫保留", "觀察離開")
COLORS = {"P": "#137967", "S": "#c5d9ef", "F": "#bd384b", "L": "#ed9512", "U": "#8354ab", "C": "#b1662b", "B": "#6b425d"}
SIDE = (("nominal", "2"), ("nominal", "5"), ("slow", "2"), ("slow", "5"))
OFFSETS = (240, 300, 540, 720, 900)
STARTS = (0, 115, 125, 135, 145)


def graphic(rows):
  records = {}
  for r in rows:
    k = r["plant"], r["delay"], r["scene"], r["mode"]
    if k in records or r["result"] not in COLORS:
      raise ValueError("Malformed outcome")
    records[k] = r
  parts = ['<svg xmlns="http://www.w3.org/2000/svg" width="1380" height="1160" viewBox="0 0 1380 1160">',
           '<title>行人走近時，提早加入停讓位置的影響</title>',
           '<desc>每一色塊代表一種車輛反應、感測延遲與腳本的組合。分別統計原來就有與新增的接觸。</desc>',
           '<rect width="1380" height="1160" fill="white"/>',
           '<g font-family="Noto Sans CJK TC, Microsoft JhengHei, sans-serif" fill="#193850">']
  marks = defaultdict(list)

  def label(x, y, content, size=16, anchor="start", weight=400, color="#193850"):
    parts.append(f'<text x="{x}" y="{y}" font-size="{size}" text-anchor="{anchor}" font-weight="{weight}" fill="{color}">{content}</text>')

  def rect(x, y, w, h, color):
    parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

  label(36, 52, "把行人走近車道的動作算進去，能少撞幾次？", 32, weight=700)
  label(36, 92, "80 組橫穿從同一輛模擬車的起點重播。統計至首次接觸或第 25 秒，零速接觸也計入。", 18)
  rect(36, 117, 1308, 40, "#203e59")
  columns = (320, 494, 659, 820, 983, 1144, 1285)
  for x, title in zip(columns, ("車頭接觸", "車側接觸", "停住", "已通過", "未結束", "避免接觸", "新增接觸"), strict=True):
    label(x, 144, title, 17, "middle", 700, "white")
  label(55, 144, "選用額外位置", 17, weight=700, color="white")
  keys = [(plant, delay, f"z{z}_{t}") for plant, delay in SIDE for z in OFFSETS for t in STARTS[1:]]
  for i, (mode, title) in enumerate(zip(MODES, TITLES, strict=True)):
    pairs = [(records[*key, "spread"], records[*key, mode]) for key in keys]
    counts = Counter(b["result"] for _, b in pairs)
    if sum(counts[k] for k in "FLSPU") != 80:
      raise ValueError("Unexpected contact category")
    avoided = sum(bool(a["contact_s"]) and not b["contact_s"] for a, b in pairs)
    added = sum(not a["contact_s"] and bool(b["contact_s"]) for a, b in pairs)
    y = 157+40*i
    if i % 2:
      rect(36, y, 1308, 40, "#eef4fa")
    label(55, y+27, title, 18, weight=700)
    for j, (x, value) in enumerate(zip(columns, [*(counts[k] for k in "FLSPU"), avoided, added], strict=True)):
      color = COLORS["P"] if j == 5 and value else COLORS["F"] if j == 6 and value else "#193850"
      label(x, y+27, str(value), 19, "middle", 700, color)
  label(36, 352, "最後兩欄逐組對照原雙源。下圖每格上排為一般車，下排為慢反應車。左欄延遲 0.2 秒，右欄 0.5 秒。", 17)
  for index, (code, text) in enumerate(zip("PSFLU", ("車尾通過", "最後停住", "車頭接觸", "車側接觸", "未結束"), strict=True)):
    rect(36+152*index, 378, 21, 17, COLORS[code])
    label(69+152*index, 393, text)
  label(1340, 393, "距離從原行穿線算起，秒數是第二人開始移動的時間。", 16, "end")

  def block(x, y, w, title, names, scenes):
    rect(x, y, w, 35, "#e7f0f7")
    label(x+w/2, y+24, title, 18, "middle", 700)
    for col, (name, scene) in enumerate(zip(names, scenes, strict=True)):
      center = round(x+w*(col+.5)/len(names))
      label(center, y+61, name, 15, "middle")
      for j, mode in enumerate(MODES):
        for i, pair in enumerate(SIDE):
          code = records.pop((*pair, scene, mode))["result"]
          if code in ("B", "C"):
            raise ValueError("Contact missing from chart legend")
          marks[code].append(f"M{center-19+20*(i%2)} {y+74+j*36+15*(i//2)}h18v13h-18Z")

  for y in (420, 656, 892):
    for i, title in enumerate(TITLES):
      label(36, y+94+i*36, title, 17, weight=700)
  for i, z in enumerate(OFFSETS):
    block(140+i*242, 420, 234, f"前方 {z/100:.1f} m", ("路邊", "11.5", "12.5", "13.5", "14.5"),
          [f"z{z}_{t}" for t in STARTS])
  block(140, 656, 469, "沒有進入車道", ("路邊停留", "路邊折返", "誤報一幀", "誤報七幀"), ("edge", "return", "flash", "echo"))
  block(617, 656, 725, "第二人進入車道，觀測有誤", ("低矮", "早失訊", "假淨空", "晚失訊", "多估 1 m", "少估 1 m"),
        ("low", "lost", "blank", "late", "plus", "minus"))
  block(140, 892, 469, "每秒 3 m 橫穿", ("2.4 m", "5.4 m", "右側 5.4 m", "9.0 m"), ("run24", "run54", "right54", "run90"))
  block(617, 892, 477, "沒有進入或車角訊號跳動", ("遠側停留", "遠側折返", "一幀位移", "持續位移"),
        ("freeze", "reverse", "twitch", "jump"))
  block(1102, 892, 240, "仍有行人", ("途中失訊", "誤報折返"), ("silence", "substitute"))
  if records:
    raise ValueError("Unplotted outcome")
  for code, path in marks.items():
    parts.append(f'<path d="{"".join(path)}" fill="{COLORS[code]}"/>')
  label(36, 1139, "各法保留原停讓。相機及車角測距都是理想假設，沒有量測車機或加裝的 ACC。車側接觸可能發生於車輛停止後。", 17)
  return "\n".join([*parts, "</g>", "</svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("table", type=Path)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  with args.table.open(newline="") as stream:
    args.out.write_text(graphic(csv.DictReader(stream)), encoding="utf-8")


if __name__ == "__main__":
  main()
