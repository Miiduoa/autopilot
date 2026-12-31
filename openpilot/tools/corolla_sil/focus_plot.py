"""Render the recorded event times in case 77 as a standalone accessible SVG."""
import argparse
import csv
from pathlib import Path
from xml.sax.saxutils import escape


def read(path):
  with path.open(newline="", encoding="utf-8") as f:
    return list(csv.DictReader(f))


def render(reports):
  matches = read(reports/"focus_match.csv")
  traces = {r["mode"]: r for r in read(reports/"focus_trace.csv")}
  svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 552" width="1120" height="552" role="img" aria-labelledby="heading desc">',
         '<title id="heading">第 77 組從追蹤到接觸的時間線</title>',
         '<desc id="desc">三種影像輸入下，模擬車都接觸第 5 號行人。圖中時間由同一片段起點算起。</desc>',
         '<rect width="1120" height="552" fill="#f7f9fc"/>',
         '<g font-family="Noto Sans CJK TC, PingFang TC, Microsoft JhengHei, sans-serif">']

  def label(x, y, text, *, size=17, weight=400, color="#182e43", align="start"):
    svg.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" font-weight="{weight}" fill="{color}" ' +
               f'text-anchor="{align}">{escape(text)}</text>')

  def axis(t):
    return 190.+(t-1.)*214.

  def marker(t, y, h, color):
    svg.append(f'<path d="M{axis(t):.2f} {y}v{h}" stroke="{color}" stroke-width="2"/>')

  colors = ("#bcc8da", "#4776ae", "#a76905", "#007b72")
  label(36, 46, "第 77 組　從追蹤行人到車身接觸", size=25, weight=700)
  label(36, 79, "同一名行人・慢反應車・速度積分重建　｜　標記為片段開始後的秒數", color="#455b72")
  for i, title in enumerate(("開始標註至建立追蹤", "追蹤至選定停讓位置", "選定後至減速標記或接觸", "減速標記至接觸")):
    x = (36, 288, 540, 848)[i]
    svg.append(f'<rect x="{x}" y="106" width="19" height="15" rx="2" fill="{colors[i]}"/>')
    label(x+28, 120, title, size=16)
  for i in range(8):
    time = 1.+i*.5
    label(axis(time), 166, f"{time:.1f}", color="#526578", align="middle", size=16)
    marker(time, 177, 289, "#dfe7ef")
  label(1078, 166, "接觸時速", size=16, color="#526578", align="end")
  for i, (mode, title) in enumerate((("prior", "原始五區"), ("confirmed", "新增三區"), ("late", "三區晚一幀"))):
    row = traces[mode]
    if row["contact_id"] != "5" or row["run"] != "77" or row["first_person"] != "5":
      raise ValueError("Unexpected scenario or target")
    source = [r for r in matches if r["source"] == row["first_source"]]
    start = min(float(r["time_s"]) for r in source)
    tracked = min(float(r["time_s"]) for r in source if r["track"])
    target, contact = float(row["first_s"]), float(row["contact_s"])
    decel = float(row["decel_s"] or contact)
    y = 222+99*i
    label(36, y+5, title, size=18, weight=600)
    times = (start, tracked, target, decel, contact)
    if not 1. <= start <= tracked <= target <= decel <= contact <= 4.5:
      raise ValueError("Event outside plot")
    for a, b, color in zip(times[:-1], times[1:], colors, strict=True):
      if b > a:
        svg.append(f'<rect x="{axis(a):.2f}" y="{y-12}" width="{axis(b)-axis(a):.2f}" height="24" fill="{color}"/>')
    marker(contact, y-17, 34, "#a22736")
    label(axis(tracked), y+36, f"追蹤 {tracked:.2f}", size=15, color=colors[1], align="middle")
    label(axis(target), y-23, f"選定 {target:.2f}", size=15, color="#865306", align="middle")
    if decel < contact:
      label(axis(decel), y+36, f"減速 {decel:.2f}", size=15, color=colors[3], align="middle")
    label(axis(contact), y+36, f"{contact:.4f}", size=15, color="#a22736", align="middle")
    label(1078, y+6, f"{float(row['impact_kph']):.2f} km/h", size=18, weight=700, align="end", color="#942131")
  label(36, 505, "減速標記取模擬車減速度首次達 0.5 m/s² 的時間。原始五區在接觸前未達此值。", size=16)
  label(36, 532, "KITTI 0015　第 30 幀起算　｜　離線縱向模擬，未量測實車或 comma 3X。", size=15, color="#526578")
  return "\n".join([*svg, "</g>", "</svg>", ""])


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("reports", type=Path)
  parser.add_argument("--svg", type=Path, required=True)
  args = parser.parse_args()
  if args.svg.suffix != ".svg":
    parser.error("Expected SVG")
  args.svg.write_text(render(args.reports), encoding="utf-8")
