"""Draw the rounding and follower sensitivity from derived, rounded reports only."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report

BLUE, ORANGE, TEAL = "#1b5f94", "#b7440e", "#007467"
INK, NOTE, GRID = "#172e43", "#475f70", "#d2dfe6"
NAMES = {"live40": ("每 2 像素取樣", BLUE), "dense": ("每 1 像素取樣", ORANGE), "env1": ("每 1 像素，計入取整誤差", TEAL)}


def render(swaps, events):
  by_mode = {r["mode"]: r for r in swaps}
  curves = {name: [r for r in events if r["profile"] == name] for name in NAMES}
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 890" role="img" aria-labelledby="title desc">',
         '<title id="title">第一幀的外接框與三次獨立模擬的後車間隔</title>',
         '<desc id="desc">左邊和上邊同時相差一像素便跨過停讓判定線。下圖顯示後車間隔到最近距離或首次接觸。</desc>',
         '<rect width="1100" height="890" fill="#f7fafc"/><g font-family="Noto Sans CJK TC, Noto Sans CJK SC, sans-serif">']

  def text(x, y, label, size=18, color=INK, bold=400, align="start"):
    svg.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" font-weight="{bold}" '+
               f'text-anchor="{align}">{label}</text>')

  def line(x, y, x2, y2, color=GRID, width=1, dash=""):
    dotted = f' stroke-dasharray="{dash}"' if dash else ""
    svg.append(f'<path d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" stroke-width="{width}"{dotted}/>')

  def dot(x, y, color):
    svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6" fill="{color}" stroke="white" stroke-width="1.5"/>')

  text(56, 45, "KITTI 0013   /   第 279 幀起   /   一般反應車   /   傳輸延遲 0.5 秒", 18, NOTE, 600)
  text(56, 99, "同一個行人框，兩條邊各移一像素就跨過判定線", 35, INK, 700)
  text(56, 137, "只改第一幀右側行人框，其餘畫面維持每 2 像素取樣。橫向位置是模型估計值。", 20, NOTE)
  text(56, 191, "改動的邊", 18, NOTE)
  text(258, 191, "估計位置（公尺）", 18, NOTE)
  text(819, 191, "停讓線生效", 18, NOTE)
  text(1042, 191, "後車結果", 18, NOTE, align="end")

  def position(x):
    return 266.+(x-1.17)*11000.

  boundary = position(1.20)
  line(boundary, 209, boundary, 374, NOTE, 2, "5 5")
  text(boundary, 191, "1.20", 18, NOTE, 600, "middle")
  for i, (mode, label) in enumerate((("2222", "原框"), ("2left", "左邊向右"), ("2top", "上邊向下"), ("2both", "兩邊一起"))):
    row = by_mode[mode]
    x, y = float(row["x0_m"]), 228+42*i
    c = ORANGE if row["d15_contact_s"] else BLUE
    text(56, y+6, label, 20)
    line(254, y, 768, y)
    dot(position(x), y, c)
    text(position(x)+(15 if x > 1.2 else -15), y-6, f"{x:.4f}", 17, c, 600, "start" if x > 1.2 else "end")
    text(837, y+6, f'{float(row["wait_s"]):.1f} 秒', 20, c, 600)
    status = f'{float(row["d15_contact_s"]):.2f} 秒追撞' if row["d15_contact_s"] else f'餘 {100*float(row["d15_min_gap_m"]):.0f} 公分'
    text(1042, y+6, status, 20, c, 600, "end")
  line(56, 396, 1042, 396)
  text(56, 444, "改成全程固定取樣後，後車間隔如何變化", 27, INK, 700)
  text(56, 479, "後車初距 10 公尺，反應延遲 1.5 秒，最大減速度 2.5 m/s²。各曲線畫到最近點或首次接觸。", 18, NOTE)

  def time(t):
    return 112.+(t-4.5)*935.

  def gap(g):
    return 788.-160.*g

  for i, (label, color) in enumerate(NAMES.values()):
    x = (108, 381, 656)[i]
    line(x, 521, x+34, 521, color, 4)
    text(x+45, 528, label, 19, color, 600)
  text(56, 557, "公尺", 16, NOTE)
  for g in (0., .25, .5, .75, 1., 1.25):
    y = gap(g)
    line(112, y, 804, y, NOTE if not g else GRID)
    text(92, y+5, f"{g:.2f}", 16, NOTE, align="end")
  for t in (4.5, 4.6, 4.7, 4.8, 4.9, 5., 5.1, 5.2):
    x = time(t)
    line(x, gap(1.32), x, gap(0.), GRID, 1, "3 5")
    text(x, 816, f"{t:.1f}", 16, NOTE, align="middle")
  text(804, 816, "秒", 16, NOTE)
  for name, (_, color) in NAMES.items():
    rows = [r for r in curves[name] if float(r["t"]) >= 4.5]
    coords = " ".join(f'{time(float(r["t"])):.2f},{gap(float(r["gap_m"])):.2f}' for r in rows)
    svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="4"/>')
    last = rows[-1]
    close = float(last["gap_m"])
    x, y = time(float(last["t"])), gap(close)
    dot(x, y, color)
    ty = {"live40": 699, "env1": 746, "dense": 788}[name]
    line(x+8, y, 831, ty, color, 1.3)
    status = f'最近 {close*100:.1f} 公分' if close else f'{float(last["t"]):.2f} 秒追撞'
    text(845, ty+6, status, 19, color, 600)
  text(56, 861, "上圖只改第一幀，下圖改全段。皆為合成觀測與假設後車，無實車量測。", 17, NOTE)
  return "\n".join([*svg, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("directory", type=Path)
  args = parser.parse_args()
  swaps, events = [bound_report.read(args.directory/f"lattice_{name}.csv") for name in ("swaps", "event")]
  (args.directory/"lattice_event.svg").write_text(render(swaps, events), encoding="utf-8")


if __name__ == "__main__":
  main()
