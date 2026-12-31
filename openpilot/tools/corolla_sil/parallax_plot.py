"""Plot timing sensitivity to two groups of recorded approach warnings on run 107."""
import argparse
from pathlib import Path

from openpilot.tools.corolla_sil import bound_report


def render(timeline, losses):
  rows = {r["omit"]: r for r in losses if r["keep_s"] == "2.0"}
  end = float(rows["all"]["until_s"])
  predicted = [(float(r["received_s"]), r["people3"]) for r in timeline if r["people3"] and float(r["received_s"]) >= 9.5]
  assert predicted and all(k in ("83", "-") for t, k in predicted)
  ink, grey, teal, gold, red = "#142E42", "#445D70", "#00796C", "#BA6A12", "#B23B30"
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 760" role="img" aria-labelledby="title desc">',
         '<title id="title">第 107 組，移除接近警示的起步時間比較</title>',
         '<desc id="desc">拿掉未配對的一次警示，車子便在片尾前零點四八秒起步。四次重播皆未接觸行人。</desc>',
         '<rect width="1140" height="760" fill="#F8FAFA"/><g font-family="Noto Sans CJK TC, Noto Sans CJK SC, sans-serif">']

  def x(t):
    return 272.+(t-9.5)*122.

  def line(x1, y1, x2, y2, color, width=1):
    svg.append(f'<path d="M{x1:.1f} {y1} L{x2:.1f} {y2}" stroke="{color}" stroke-width="{width}"/>')

  def label(xx, y, message, size=18, color=ink, weight=400, anchor="start"):
    svg.append(f'<text x="{xx:.1f}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{message}</text>')

  label(54, 48, "第 107 組   /   未通報的行人偵測失效   /   桌面模擬", 19, grey, 600)
  label(54, 105, "少一筆未配對的警示，車就會在片尾前起步", 39, ink, 700)
  label(54, 149, "預測未來 3 秒的橫向移動，警示再保留 2 秒。只刪除指定時點的預告，保留原始物體觀測。", 20, grey)
  for t in (9.5, 10.5, 11.5, 12.5, 13.5, 14.5, end):
    line(x(t), 208, x(t), 615, "#CFDDE2")
    label(x(t), 198, f"{t} 秒", 16, grey, 500, "middle")
  label(54, 269, "接近預告收件", 20, ink, 600)
  for t, person in predicted:
    color = teal if person == "83" else gold
    svg.append(f'<circle cx="{x(t):.1f}" cy="262" r="5" fill="{color}"/>')
  label(x(11.7), 241, "配到第 83 號", 18, teal, 600, "middle")
  label(x(13.7), 241, "未配到行人", 18, gold, 600, "middle")
  line(54, 298, 1086, 298, "#CFDDE2")
  for j, (key, name) in enumerate((("all", "全部保留"), ("last", "移除未配對的一筆"), ("first", "移除第 83 號七筆"), ("both", "移除全部八筆"))):
    r = rows[key]
    y = 355+80*j
    label(54, y+6, name, 19, ink, 600)
    start = float(r["launch_s"]) if r["launch_s"] else end
    line(x(9.5), y, x(start), y, "#33739C", 8)
    if r["launch_s"]:
      line(x(start), y, x(end), y, red, 8)
      svg.append(f'<circle cx="{x(start):.1f}" cy="{y}" r="8" fill="{red}"/>')
      label(x(start), y-17, f'{start:.2f} 秒起步，前進 {float(r["travel_m"]):.3f} m', 18, red, 600, "end")
    else:
      label(x(end), y-17, "至片尾仍靜止", 18, "#225D80", 600, "end")
  line(54, 640, 1086, 640, "#CFDDE2")
  label(54, 686, "藍線為停車，紅線為起步後的觀察時間。四次都沒有行人接觸，其中兩次在車前有人時起步。", 19, grey)
  label(54, 721, "第 13.7 秒的訊號來源未明。配對只在事後檢查位置，不能證明感測器辨識出行人。", 19, grey)
  return "\n".join([*svg, "</g></svg>", ""])


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("out", type=Path)
  args = parser.parse_args()
  image = render(*(bound_report.read(args.out/f"parallax_{k}.csv") for k in ("timeline", "loss")))
  (args.out/"parallax_launch.svg").write_text(image, encoding="utf-8")


if __name__ == "__main__":
  main()
