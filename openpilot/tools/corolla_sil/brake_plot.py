"""Draw the last 1.20 seconds of an observed stopped interval in desktop replay."""
import argparse
from itertools import pairwise
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report


def render(rows):
  methods = ("receipt", "rest")
  tick = {(r["method"], round(100*float(r["t"]))): r for r in rows}
  times = range(2080, 2200)
  if len(tick) != len(rows) or set(tick) != {(m, i) for m in ("command", *methods) for i in (*range(1450, 1470), *times)}:
    raise ValueError("Missing comparison samples")
  ink, muted, rule, gold, blue = "#122D40", "#405D70", "#DDE7EC", "#AB4820", "#006B84"
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1060 674" role="img" aria-labelledby="title desc">',
         '<title id="title">車停住後仍切換控制模式</title>',
         '<desc id="desc">一般反應模型。最後一點二秒中兩組車速都是零，收件比較組有十三次模式切換，靜止對照組沒有。兩組命令均為負值。</desc>',
         '<rect width="1060" height="674" fill="#FAFCFD"/><g font-family="Noto Sans CJK TC,Noto Sans CJK SC,sans-serif">']

  def text(x, y, value, size=18, color=ink, weight=400, anchor="start"):
    svg.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

  def path(line, color=rule, width=1.5):
    svg.append(f'<path d="{line}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round"/>')

  def x(i):
    return 156+7*(i-2080)

  text(46, 46, "平路跟停模擬   /   一般反應   /   前車前移 8 公尺，14.50 秒失去兩路訊號", 18, muted, 600)
  text(46, 96, "最後 1.2 秒都沒動，控制模式仍可能反覆切換", 35, ink, 700)
  text(46, 143, "縱向控制模式", 21, ink, 700)
  for i in range(2080, 2201, 20):
    path(f"M{x(i)} 158V274 M{x(i)} 367V542")
    text(x(i), 572, f"{i/100:.1f}", 17, muted, 500, "middle")
  for value in (0., -.5, -1., -1.5):
    y = 367-110*value
    path(f"M156 {y}H996")
    text(136, y+6, f"{value:g}", 17, muted, 400, "end")
  text(46, 346, "模擬 PCM 收到的加速度命令（m/s²）", 21, ink, 700)
  for j, (method, color, label) in enumerate(zip(methods, (gold, blue), ("收件比較", "靜止對照"), strict=True)):
    base = 169+j*68
    text(46, base+25, label, 20, color, 700)
    stream = [tick[method, i] for i in times]
    switches = sum(r["stopping"] != s["stopping"] for r, s in pairwise(stream))
    if switches != (13, 0)[j] or any(float(r["speed"]) or not -1.5 < float(r["decoded"]) < 0 for r in stream):
      raise ValueError("Review annotations for new comparison")
    text(996, 143+j*174, f"{label}   {switches} 次切換", 18, color, 600, "end")
    for key in ("stopping", "decoded"):
      points = []
      for i, r in zip(times, stream, strict=True):
        y = base+32*(1-int(r[key])) if key == "stopping" else round(367-110*float(r[key]), 2)
        points.append((f"M{x(i)} {y}" if not points else f"V{y}")+f"H{x(i+1)}")
      path("".join(points), color, 3.5)
  text(46, 612, "橫軸為秒。上圖每列高位為停車模式，低位為速度控制。下圖保留最近一筆收件值。", 18, muted)
  text(46, 642, "靜止對照仍可能選到較弱的煞車命令。圖內只有合成車況，無實車油壓或加裝模組量測。", 18, muted)
  return "\n".join([*svg, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  svg = render(bound_report.read(args.out/"brake_events.csv"))
  (args.out/"brake_modes.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
  main()
