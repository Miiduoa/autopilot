"""Draw actual PCM requests and travel during the short departure failure. No extrapolation."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report


def render(rows):
  modes = ("progress", "depart")
  ticks = {(r["method"], round(float(r["t"])*100)): r for r in rows}
  if len(ticks) != len(rows) or set(ticks) != {(m, i) for m in modes for i in range(1165, 1301)}:
    raise ValueError("Expected both complete event streams")
  cut = next(i for i in range(1165, 1301) if not int(ticks["progress", i]["observation"]))
  change = next(i for i in range(1165, 1301) if int(ticks["depart", i]["extra"]))
  stop = next(i for i in range(change, 1301) if not float(ticks["depart", i]["v_kph"]))
  if (cut, change, stop) != (1175, 1200, 1248):
    raise ValueError("Review event labels against the new simulation")
  red, blue, dark, light, gray = "#AE432A", "#006D8F", "#153448", "#DCE6EC", "#405D70"
  parts = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 890" role="img" aria-labelledby="title desc">',
           '<title id="title">跟停後的命令與位移</title>',
           '<desc id="desc">11.75 秒失去前車，兩組皆微動。12 秒起兩組命令不同，延續停車的一組在 12.48 秒再停。</desc>',
           '<rect width="1080" height="890" fill="#FAFCFD"/><g font-family="Noto Sans CJK TC,Noto Sans CJK SC,sans-serif">']

  def text(x, y, s, size=19, color=dark, weight=400, anchor="start"):
    parts.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>')

  def line(x1, y1, x2, y2, color, width=1, dash="none"):
    parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}" stroke-dasharray="{dash}"/>')

  def x(i):
    return 114+(i-1165)*9

  text(46, 46, "Altis 1.8 汽油版   /   一般反應模型   /   前車仍在原地，兩路先誤報前移再消失", 18, gray, 600)
  text(46, 96, "兩次都有微動，差別在第 12 秒的命令", 36, dark, 700)
  for left, color, label in ((50, dark, "兩組重疊"), (262, red, "上輪位移確認"), (546, blue, "失去前車後延續停車要求")):
    line(left, 140, left+46, 140, color, 5)
    text(left+58, 147, label, 20, color, 600)
  for key, title, top, marks in (("pcm", "模擬 PCM 收到的加速度命令（m/s²）", 235, (-1, 0, 1, 2)),
                                 ("dx_mm", "自跟停位置前進的距離（mm）", 554, (0, 25, 50, 75, 100))):
    text(46, top-46, title, 22, dark, 700)

    def y(value, start=top, grid=marks):
      return round(start+208*(grid[-1]-value)/(grid[-1]-grid[0]), 2)

    for v in marks:
      line(114, y(v), 1014, y(v), light if v else "#91ACBA", 1.5)
      text(92, y(v)+6, str(v), 17, gray, 400, "end")
    for i in (cut, change, stop):
      line(x(i), top, x(i), top+208, "#6D8A99", 1.5, "5 5")
      text(x(i), top+233, f"{i/100:.2f} s", 17, gray, 600, "middle")
    if key == "pcm":
      for i, label in ((cut, "失去前車"), (change, "命令分開"), (stop, "再度停住")):
        text(x(i), top-11, label, 18, gray, 600, "middle")
    different = next(i for i in range(1165, 1266) if ticks["progress", i][key] != ticks["depart", i][key])
    for mode, color, start, end in ((modes[0], dark, 1165, different-1), (modes[0], red, different-1, 1265),
                                    (modes[1], blue, different-1, 1265)):
      path = [f'M{x(start)} {y(float(ticks[mode, start][key]))}']
      for i in range(start+1, end+1):
        value = y(float(ticks[mode, i][key]))
        path.append(f"H{x(i)}V{value}" if key == "pcm" else f"L{x(i)} {value}")
      parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="4" stroke-linejoin="round"/>')
    if key == "dx_mm":
      final = float(ticks["depart", stop][key])
      parts.append(f'<circle cx="{x(stop)}" cy="{y(final)}" r="5" fill="{blue}"/>')
      text(x(stop)+10, y(final)+28, f"停在 {final:.2f} mm", 18, blue, 700)
  text(46, 833, "圖示 11.65 至 12.65 秒。上輪方法在 14.58 秒接觸前車，延續停車的一組再停後至 21.99 秒未動。", 18, gray)
  text(46, 864, "前車真的離開時也會誤停。這是合成輸入的電腦模擬，尚未驗證加裝的全速域 ACC 模組。", 18, gray)
  return "\n".join([*parts, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  svg = render(bound_report.read(args.out/"departure_events.csv"))
  (args.out/"departure_pcm.svg").write_text(svg, encoding="utf-8")


if __name__ == "__main__":
  main()
