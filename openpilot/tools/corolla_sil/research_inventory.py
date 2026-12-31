"""List local desktop regression modules by environment and workload. Does not import or run tests."""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PREFIX = "openpilot.tools.corolla_sil."
EXTERNAL = ("opendbc.safety.tests.test_corolla_pcs", "openpilot.selfdrive.navigation.tests.test_navigation")
GROUPS = ("core", "extended", "vision", "long")
VISION = (
  "test_road_data", "test_road_model", "test_road_eval", "test_road_evidence",
  "test_road_footprint", "test_road_single", "test_road_geometry_evidence", "test_camera_stereo",
  "test_camera_inference_evidence", "test_camera_lag", "test_camera_lag_evidence", "test_camera_consensus",
  "test_road_dropout", "test_road_dropout_evidence", "test_road_health", "test_camera_tiles",
  "test_camera_tile_holdout",
)
EXTENDED = (
  "test_crossing", "test_crossing_oracle", "test_drive_check_pcs", "test_group_sweep",
  "test_group_yield", "test_junction", "test_junction_conflicts", "test_junction_distance",
  "test_junction_feedback", "test_junction_path", "test_occlusion", "test_occlusion_bias",
  "test_pcs_faults", "test_pcs_timing", "test_restart", "test_scooter",
  "test_scooter_horizon", "test_scooter_view", "test_tracking_noise", "test_yield_view",
  "test_yielding",
)
LONG = ("test_corolla_sil", "test_drive_check", "test_map_dropout",)


def groups(root=ROOT):
  names = {path.stem for path in root.glob("test_*.py") if path.is_file()}
  separate = VISION+EXTENDED+LONG
  if len(set(separate)) != len(separate) or set(separate)-names:
    raise ValueError(f"Duplicate or missing assigned modules: {sorted(set(separate)-names)}")
  if any(not name.isidentifier() for name in names):
    raise ValueError("Invalid module name")
  result = {"core": tuple(sorted(names-set(separate))), "extended": EXTENDED, "vision": VISION, "long": LONG}
  if not result["core"] or sum(map(len, result.values())) != len(names):
    raise ValueError("Empty or incomplete inventory")
  return {k: tuple(PREFIX+name for name in v)+(EXTERNAL if k == "core" else ()) for k, v in result.items()}


def main():
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("group", choices=GROUPS+("counts",))
  args = parser.parse_args()
  inventory = groups()
  if args.group == "counts":
    for name, items in inventory.items():
      print(name, len(items))
  else:
    print(*inventory[args.group], sep="\n")


if __name__ == "__main__":
  main()
