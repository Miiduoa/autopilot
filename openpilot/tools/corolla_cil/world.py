"""
The 3D world the cameras look at: MetaDrive roads, other road users, and the two road cameras of a comma 3X.

Nothing here moves by MetaDrive's own physics. The ego car is put where the vehicle model in plant.py says it is,
and every other road user follows the script of the scenario. MetaDrive only has to draw the two camera images.
That keeps a run repeatable to the pixel and makes the car that is being tested the fitted Corolla, not MetaDrive's.

Coordinates along a road are (s, lane, d): s in meters along the route, lane 0 is the left lane of the driving direction,
d is the offset from that lane's center, positive to the LEFT.
"""
import math
from dataclasses import dataclass
from typing import Any

import numpy as np

LANE_WIDTH = 3.5         # m, the usual width of a lane on a Taiwanese provincial road or freeway
CAMERA_HEIGHT = 1.22     # m, where openpilot assumes the device sits
CAMERA_TO_FRONT = 1.52   # m from the device to the front bumper, the offset openpilot itself uses for the radar
CAMERA_TO_REAR_AXLE = 2.12  # m, Corolla: 2.70 m wheelbase, device roughly 0.58 m behind the front axle
CAR_WIDTH = 1.78         # m, 12th generation Corolla
CAM_W, CAM_H = 1928, 1208   # what the comma 3X road cameras deliver
ROAD_FOCAL, WIDE_FOCAL = 2648., 567.   # pixels, the focal lengths openpilot assumes for the two road cameras of a comma 3X
# The driving model only looks at the middle of the wide camera's image (x 645-1283, y 415-734 when the device is mounted
# straight). Drawing the middle half of the frame gives it exactly the same pixels at a fraction of the cost.
WIDE_WINDOW = 2


def straight(length: float) -> dict:
  return {"id": "S", "pre_block_socket_index": 0, "length": float(length)}


def curve(radius: float, angle: float, left: bool = True) -> dict:
  # MetaDrive: dir 0 turns left, 1 turns right
  return {"id": "C", "pre_block_socket_index": 0, "length": 1.0, "radius": float(radius), "angle": float(angle), "dir": 0 if left else 1}


@dataclass
class RoutePoint:
  x: float
  y: float
  heading: float     # rad, counter-clockwise
  curvature: float   # 1/m, positive to the left


class Route:
  """The chain of lanes the ego car is meant to follow, as one long coordinate.

  s is measured along the lane it is asked for: in a curve the outer lane is longer than the inner one."""
  def __init__(self, road_network, start_lane):
    self.segments = []   # (where each lane of that road starts, lanes of that road ordered left to right)
    start, end, _ = start_lane.index
    self.lane_count = len(road_network.graph[start][end])
    s0 = [0.0] * self.lane_count
    seen = set()
    while (start, end) not in seen:
      seen.add((start, end))
      lanes = road_network.graph[start][end]
      self.segments.append((tuple(s0), lanes))
      s0 = [s + lanes[min(i, len(lanes) - 1)].length for i, s in enumerate(s0)]
      nxt = [n for n in road_network.graph.get(end, {}) if not n.startswith("-")]
      if not nxt:
        break
      start, end = end, nxt[0]
    self.length = min(s0)

  def _lane(self, lane: int) -> int:
    return min(lane, self.lane_count - 1)

  def _segment(self, s: float, lane: int):
    for s0, lanes in reversed(self.segments):
      if s >= s0[lane]:
        return s0[lane], lanes
    return self.segments[0][0][lane], self.segments[0][1]

  def point(self, s: float, lane: int = 0, d: float = 0.0) -> RoutePoint:
    lane = self._lane(lane)
    s0, lanes = self._segment(s, lane)
    ln = lanes[min(lane, len(lanes) - 1)]
    lon = s - s0
    # MetaDrive's lateral coordinate grows to the right of the driving direction
    x, y = ln.position(lon, -d)
    h0, h1 = ln.heading_theta_at(max(lon - 0.5, 0.0)), ln.heading_theta_at(min(lon + 0.5, ln.length))
    dh = (h1 - h0 + math.pi) % (2 * math.pi) - math.pi
    span = min(lon + 0.5, ln.length) - max(lon - 0.5, 0.0)
    return RoutePoint(float(x), float(y), float(ln.heading_theta_at(lon)), dh / span if span > 1e-6 else 0.0)

  def project(self, x: float, y: float, s_hint: float, lane: int = 0) -> tuple[float, float]:
    """(s, d) of a point, d relative to the center of `lane`. Searches near s_hint, the route may cross itself."""
    lane = self._lane(lane)
    best = None
    for s0s, lanes in self.segments:
      s0 = s0s[lane]
      ln = lanes[min(lane, len(lanes) - 1)]
      if s0 > s_hint + 80. or s0 + ln.length < s_hint - 80.:
        continue
      lon, lat = ln.local_coordinates((x, y))
      lon_c = min(max(lon, 0.0), ln.length)
      cost = abs(lat) + abs(lon - lon_c)
      if best is None or cost < best[0]:
        best = (cost, s0 + lon_c, -lat)
    assert best is not None, "the point is nowhere near the route"
    return best[1], best[2]


class World:
  def __init__(self, blocks: list[dict], lanes: int = 2, lane_width: float = LANE_WIDTH, render_scale: int = 1, daytime: str = "13:00",
               wide_camera: bool = True):
    from metadrive.component.map.pg_map import MapGenerateMethod
    from metadrive.component.sensors.rgb_camera import RGBCamera
    from metadrive.envs.metadrive_env import MetaDriveEnv
    from metadrive.obs.image_obs import ImageObservation
    from panda3d.core import GraphicsOutput, Texture, Vec3

    class Camera(RGBCamera):
      """keeps a copy of the image in RAM as it is drawn, reading it back from the GPU afterwards is much slower"""
      focal, window = ROAD_FOCAL, 1

      def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cpu_texture = Texture()
        buffer: Any = self.buffer
        buffer.addRenderTexture(self.cpu_texture, GraphicsOutput.RTMCopyRam)
        self.get_lens().setFov(math.degrees(2 * math.atan(CAM_W / self.window / 2 / self.focal)))
        self.get_lens().setNear(0.1)

      def rgb(self) -> np.ndarray:
        tex = self.cpu_texture
        img = np.frombuffer(tex.getRamImageAs("RGB").getData(), dtype=np.uint8)
        return img.reshape((tex.getYSize(), tex.getXSize(), 3))[::-1]

    class WideCamera(Camera):
      focal, window = WIDE_FOCAL, WIDE_WINDOW

    ImageObservation.observe = lambda self, *args, **kwargs: self.state   # the gym observation is not used, do not render it twice

    self.scale = render_scale
    self.wide_camera = wide_camera
    w, h = CAM_W // render_scale, CAM_H // render_scale
    sensors = {"rgb_road": (Camera, w, h)}
    if wide_camera:
      sensors["rgb_wide"] = (WideCamera, w // WIDE_WINDOW, h // WIDE_WINDOW)
    self.env = MetaDriveEnv({
      "use_render": False,
      "vehicle_config": {"enable_reverse": False, "render_vehicle": False, "image_source": "rgb_road"},
      "sensors": sensors,
      "image_on_cuda": False,
      "image_observation": True,
      "interface_panel": [],
      "out_of_route_done": False,
      "on_continuous_line_done": False,
      "crash_vehicle_done": False,
      "crash_object_done": False,
      "crash_human_done": False,
      "traffic_density": 0.0,
      "map_config": {"type": MapGenerateMethod.PG_MAP_FILE, "lane_num": lanes, "lane_width": lane_width, "config": [None] + blocks},
      "decision_repeat": 1,
      "physics_world_step_size": 0.01,
      "preload_models": False,
      "show_logo": False,
      "anisotropic_filtering": False,
      "daytime": daytime,
      "log_level": 50,
    })
    self.env.reset()
    self.engine = self.env.engine
    self.ego = self.env.agent
    self.lane_width = lane_width
    self.route = Route(self.env.current_map.road_network, self.ego.lane)
    self._vec3 = Vec3
    self.actors: dict[str, Any] = {}
    for name in sensors:
      cam = self.engine.sensors[name].get_cam()
      cam.reparentTo(self.ego.origin)
      cam.setPos(Vec3(0.0, 0.0, CAMERA_HEIGHT))
      cam.setHpr(Vec3(0, 0, 0))
    # take the ego car out of the physics world: it goes where it is put
    self.ego.set_static(True)
    # MetaDrive's shadows follow its own chase camera, which is not used here: without this the road is darker inside a
    # 50 m circle around a point that has nothing to do with the car, with a hard edge across the road
    self.engine.pssm.toggle_shadows_mode()
    self.engine.pssm.buffer.setActive(False)
    self.engine.taskMgr.remove("PSSM.update")
    self.engine.taskMgr.remove("update main chase camera")

  # *** other road users ***
  def add_actor(self, name: str, kind: str):
    from metadrive.component.static_object.traffic_object import TrafficBarrier, TrafficCone, TrafficWarning
    from metadrive.component.traffic_participants.cyclist import Cyclist
    from metadrive.component.traffic_participants.pedestrian import Pedestrian
    from metadrive.component.vehicle.vehicle_type import LVehicle, MVehicle, SVehicle, XLVehicle
    vehicles = {"car": MVehicle, "small_car": SVehicle, "suv": LVehicle, "truck": XLVehicle}
    if kind in vehicles:
      cfg = self.engine.global_config["vehicle_config"].copy()
      cfg.update({"render_vehicle": True, "spawn_lane_index": self.ego.lane.index, "spawn_longitude": 0.0, "spawn_lateral": 0.0,
                  "show_navi_mark": False, "show_dest_mark": False, "show_line_to_dest": False, "show_line_to_navi_mark": False,
                  "show_lidar": False, "show_lane_line_detector": False, "show_side_detector": False}, allow_add_new_key=True)
      obj = self.engine.spawn_object(vehicles[kind], vehicle_config=cfg)
    elif kind == "pedestrian":
      obj = self.engine.spawn_object(Pedestrian, position=[0, 0], heading_theta=0.0)
    elif kind == "cyclist":
      obj = self.engine.spawn_object(Cyclist, position=[0, 0], heading_theta=0.0)
    else:
      cls = {"cone": TrafficCone, "barrier": TrafficBarrier, "warning": TrafficWarning}[kind]
      obj = self.engine.spawn_object(cls, position=[0, 0], heading_theta=0.0)
    obj.set_static(True)
    self.actors[name] = obj
    return obj

  def place_actor(self, name: str, x: float, y: float, heading: float, speed: float = 0.0, visible: bool = True) -> None:
    obj = self.actors[name]
    if not visible:
      x, y = -1e4, -1e4   # parked far away from everything
    obj.set_position([x, y])
    obj.set_heading_theta(heading)
    if hasattr(obj, "get_speed_model") and obj.render:
      # the pedestrian has a standing and a walking figure
      model = obj.get_speed_model(max(speed, 0.0) + 0.3)
      if model != obj.current_speed_model:
        obj._instance.detachNode()
        obj._instance = type(obj)._MODEL[model].instanceTo(obj.origin)
        obj.current_speed_model = model

  # *** the ego car and what its cameras see ***
  def place_ego(self, x: float, y: float, heading: float) -> None:
    """(x, y) is the device on the windscreen, projected on the ground"""
    self.ego.set_position([x, y])
    self.ego.set_heading_theta(heading)

  def render(self) -> tuple[np.ndarray, np.ndarray]:
    self.engine.taskMgr.step()
    road = self._full(self.engine.sensors["rgb_road"].rgb())
    if not self.wide_camera:
      return road, road
    middle = self._full(self.engine.sensors["rgb_wide"].rgb())
    wide = np.zeros((CAM_H, CAM_W, 3), dtype=np.uint8)
    y0, x0 = (CAM_H - middle.shape[0]) // 2, (CAM_W - middle.shape[1]) // 2
    wide[y0:y0 + middle.shape[0], x0:x0 + middle.shape[1]] = middle
    return road, wide

  def _full(self, img: np.ndarray) -> np.ndarray:
    if self.scale > 1:
      img = np.repeat(np.repeat(img, self.scale, axis=0), self.scale, axis=1)
    return np.ascontiguousarray(img)

  def close(self) -> None:
    self.env.close()
