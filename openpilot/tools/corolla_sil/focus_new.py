"""Full KITTI image sequences for extra tests, distinct from the sparse 0013 cache."""
from openpilot.tools.corolla_sil import focus_image, kitti_detect

SAMPLES = {
  4: kitti_detect.Sample(2994431521, 3247025134, "be45d6748c31f7370e5efe7adf5d39e023d5a76506cac34b4b573faac68486b2", 1242, 375, tuple(range(314))),
  14: kitti_detect.Sample(5627214961, 5710126036, "d37d72a57b94f90bcfe6bcc599db850af01d1ae5ba3656c50e784999d0b24d29", 1224, 370, tuple(range(106))),
  13: kitti_detect.Sample(2197207547, 2484680651, "67c7e4bc3b27b97c03e1606762b517564a6c9330d30d422aece5a846ac0a6215", 1242, 375, tuple(range(340))),
}


def main() -> None:
  parser = focus_image.parser_for(SAMPLES)
  parser.add_argument("--square", action="store_true", help="Extract the original five-crop baseline instead")
  args = parser.parse_args()
  args.out.mkdir(exist_ok=True, parents=True)
  for key in args.keys:
    if args.square and (args.out/f"{key:04d}-square.npz").exists():
      kitti_detect.cached(args.out, key, "square", sample=SAMPLES[key])
    if not args.square and (args.out/f"{key:04d}-focus.npz").exists():
      focus_image.cached(args.out, key, sample=SAMPLES[key])
  if args.square:
    for key in args.keys:
      print(kitti_detect.extract(key, directory=args.directory, weights=args.weights, out=args.out,
                                 square=True, faster=False, sample=SAMPLES[key]), flush=True)
  else:
    focus_image.generate(args, SAMPLES)


if __name__ == "__main__":
  main()
