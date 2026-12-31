"""A causal synthetic sensor feeding anonymous detections to the research SIL."""
from dataclasses import dataclass, replace

import numpy as np

from openpilot.tools.corolla_sil import camera_pedestrian, edge_support, kitti_motion, moving_projection, moving_recheck
from openpilot.tools.corolla_sil import moving_replay, recheck_response, video_tracker, view_camera
from openpilot.tools.corolla_sil.moving_gate import Selection, Virtual


@dataclass(frozen=True)
class Profile:
  moving: bool
  pixels: int
  fraction: float = .5
  missing: tuple[int, ...] = ()

  def __post_init__(self):
    if (type(self.moving) is not bool or type(self.pixels) is not int or self.pixels <= 0 or not 0. <= self.fraction <= 1.
        or any(type(t) is not int or t < 0 for t in self.missing)):
      raise ValueError("Invalid synthetic sensor settings")


def motion(poses):
  """The predictor uses camera poses only. No GPS or future motion is provided."""
  p = np.stack(poses)
  empty = np.zeros(len(p))
  return kitti_motion.Motion(p, p, empty, empty, empty)


def predict(points, poses, p2, *, forecast=edge_support.predict):
  """Use only the current and five preceding observations in a fixed coordinate system."""
  # The first pose is the identity even when the buffer no longer contains t=0.
  cloud = np.concatenate(points).copy()
  cloud[:, 0] -= len(poses)-len(points)-1
  check = forecast(cloud, motion([np.eye(4), *poses[-len(points):]]), p2, start=0)
  current = (cloud[:, 0] == len(points)) & check.selected
  return tuple(sorted(map(float, check.base.reference.z[current])))


def transform(recorded, distance, moving):
  """Camera pose and recorded-to-observation transform, both at capture time."""
  if not np.isfinite(distance) or distance < 0.:
    raise ValueError("Invalid simulated displacement")
  if not moving:
    return recorded, np.eye(4)
  pose = np.eye(4)
  pose[2, 3] = distance
  relative = recorded.copy()
  relative[2, 3] -= distance
  return pose, relative


class Stream:
  """History is local to one simulated camera and one vehicle trajectory."""
  def __init__(self, world: view_camera.World, profile: Profile, delay: int, *, forecast=edge_support.predict):
    if type(delay) is not int or delay not in (2, 3, 5) or len(world.actors) != len(world.scene.poses):
      raise ValueError("Invalid capture clock")
    self.world, self.profile, self.delay = world, profile, delay
    self.forecast = forecast
    self.tracker = video_tracker.Tracker("guarded", 10.)
    self.poses: list[np.ndarray] = []
    self.points: list[np.ndarray] = []
    self.images: list[view_camera.SensorFrame] = []
    self.distances: list[float] = []
    self.reports: list[tuple[float, ...]] = []

  def capture(self, frame, distance):
    if frame != len(self.poses) or not 0 <= frame < len(self.world.actors):
      raise ValueError("Expected one capture per 100 ms")
    p = self.profile
    camera, relative = transform(self.world.scene.poses[frame], distance, p.moving)
    self.distances.append(distance)
    self.poses.append(camera)
    image = self.world.camera.observe(self.world.actors[frame], relative, p.pixels, p.fraction)
    self.images.append(image)
    boxes = image.boxes[:0] if frame in p.missing else image.boxes
    # The sensor is idealized. Its accepted visible bounds have unit score.
    scores = np.ones(len(boxes))
    ids = self.tracker.update(frame+1, boxes, scores)
    if (ids < 1).any():
      raise ValueError("Unexpected loss of a high-scoring synthetic box")
    obs = np.column_stack((ids, boxes, scores))
    points = moving_projection.points(self.world.p2, [obs])
    points[:, 0] = frame
    self.points.append(points)
    reports = predict(self.points[-6:], self.poses, self.world.p2, forecast=self.forecast) if len(points) else ()
    self.reports.append(reports)
    return reports

  def audit(self, result, decisions):
    """Repeat forecasts in batch. Reconstruct deliveries independently from the online selector."""
    n = len(self.world.actors)
    if len(self.reports) != n:
      raise ValueError("Incomplete camera history")
    np.testing.assert_array_equal(result.cols["x"][::10], self.distances)
    cloud = np.concatenate(self.points)
    check = self.forecast(cloud, motion(self.poses), self.world.p2, start=0)
    z = check.base.reference.z
    for i, row in enumerate(self.reports):
      expected = np.sort(z[check.selected & (cloud[:, 0] == i)])
      np.testing.assert_allclose(row, expected, atol=1e-9, rtol=0.)
    schedule = (((),)*self.delay + tuple(self.reports))[:n]
    plan = Virtual(schedule, False, stopped_hold=12, recheck=True)
    moving_recheck.audit(plan, result.cols["x"], decisions, result.t[-1])
    return plan


class LiveSelection(Selection):
  """Freeze each capture until its receipt. A new image cannot revise an earlier message."""
  def __init__(self, empty: Virtual, stream: Stream):
    super().__init__(empty)
    self.stream = stream

  def at(self, tick, distance):
    if tick != self.tick:
      raise ValueError("Perception tick out of order")
    if tick % 2 == 0:
      frame = tick//2
      report = self.stream.capture(frame, distance)
      when = frame + self.stream.delay
      if report and when < len(self.plan):
        depths = self.plan.depths
        self.plan = replace(self.plan, depths=(*depths[:when], report, *depths[when+1:]))
    return super().at(tick, distance)


def run(world, profile, plant, delay, *, forecast=edge_support.predict):
  stream = Stream(world, profile, delay, forecast=forecast)
  empty = Virtual(((),)*len(world.actors), False, stopped_hold=12, recheck=True)
  selector = LiveSelection(empty, stream)

  def factory(lines, speed, plant):
    replay = moving_replay.Replay(lines, speed, plant)
    replay.selection = selector
    return replay

  metrics, result, decisions = moving_replay.execute(world.scene, empty, plant, loop_factory=factory)
  plan = stream.audit(result, decisions)
  if plan != selector.plan:
    raise ValueError("Receipt clock differs from online deliveries")
  camera_pedestrian.startup(result.cols["can_valid"], result.cols["enabled"])
  metrics.update(recheck_response.deceleration(result, metrics["end_s"]))
  for gt, prefix in ((world.scene.gt, ""), (world.scene.gps_gt, "gps_")):
    clearance = recheck_response.separation(gt, result, metrics[prefix+"contact"])
    metrics.update({prefix+k: v for k, v in clearance.items()})
  return stream, (metrics, result, decisions)
