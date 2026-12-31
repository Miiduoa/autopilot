"""
From two camera images to modelV2, with the driving model that ships in this repo.

This is the body of modeld's main loop (openpilot/selfdrive/modeld/modeld.py) without the processes around it: the same
compiled model, the same warp from camera pixels to model input, the same conversion of the output to an action and to
the modelV2 message, the same lane change state machine. Only the camera frames come from somewhere else.
"""
import time
from typing import Any

import numpy as np

import openpilot.cereal.messaging as messaging
from openpilot.cereal import log
from openpilot.common.realtime import DT_MDL
from openpilot.common.transformations.camera import DEVICE_CAMERAS
from openpilot.common.transformations.model import get_warp_matrix
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.modeld.fill_model_msg import PublishState, fill_model_msg
from openpilot.selfdrive.modeld.modeld import LAT_SMOOTH_SECONDS, LONG_SMOOTH_SECONDS, ModelState, get_action_from_model
from openpilot.sunnypilot.selfdrive.controls.lib.relc import RoadEdgeLaneChangeController
from openpilot.tools.corolla_cil.world import CAM_H, CAM_W
from openpilot.tools.sim.lib.camerad import rgb_to_nv12

DEVICE = ("tizi", "ox03c10")   # comma 3X


class Frame:
  """what modeld gets from camerad: an NV12 buffer"""
  def __init__(self, rgb: np.ndarray):
    assert rgb.shape == (CAM_H, CAM_W, 3) and rgb.dtype == np.uint8
    self.data = rgb_to_nv12(rgb)


class Perception:
  def __init__(self, CP, rpy_calib=(0.0, 0.0, 0.0)):
    self.model = ModelState(CAM_W, CAM_H, False)
    self.model.warmup()
    cameras = DEVICE_CAMERAS[DEVICE]
    rpy = np.array(rpy_calib, dtype=np.float32)
    self.transforms = {"img": get_warp_matrix(rpy, cameras.narrow_road.intrinsics, False).astype(np.float32),
                       "big_img": get_warp_matrix(rpy, cameras.wide_road.intrinsics, True).astype(np.float32)}
    self.long_delay = CP.longitudinalActuatorDelay + LONG_SMOOTH_SECONDS
    self.prev_action = log.ModelDataV2.Action()
    self.publish_state = PublishState()
    self.DH = DesireHelper()
    self.RELC = RoadEdgeLaneChangeController()
    self.frame_id = 0
    self.execution_time = 0.0
    self.raw: dict[str, np.ndarray] = {}

  def update(self, road_rgb: np.ndarray, wide_rgb: np.ndarray, CS, lat_active: bool, curvature: float, lat_delay: float, timestamp_eof: int):
    """returns the modelV2 and modelDataV2SP events modeld would publish for this pair of frames"""
    bufs: dict[str, Any] = {"img": Frame(road_rgb), "big_img": Frame(wide_rgb)}
    v_ego = max(CS.vEgo, 0.0)
    self.model.lat_delay = lat_delay

    traffic_convention = np.zeros(2, dtype=np.float32)
    traffic_convention[0] = 1   # left hand drive: Taiwan drives on the right
    vec_desire = np.zeros(ModelConstants.DESIRE_LEN, dtype=np.float32)
    if 0 <= self.DH.desire < ModelConstants.DESIRE_LEN:
      vec_desire[self.DH.desire] = 1

    frame_delay = DT_MDL
    action_delay = DT_MDL / 2
    lat_action_t = lat_delay + LAT_SMOOTH_SECONDS + frame_delay + action_delay
    long_action_t = self.long_delay + frame_delay + action_delay
    inputs = {"desire_pulse": vec_desire, "traffic_convention": traffic_convention,
              "action_t": np.array([lat_action_t, long_action_t], dtype=np.float32)}

    t0 = time.perf_counter()
    out = self.model.run(bufs, self.transforms, inputs)
    self.execution_time = time.perf_counter() - t0
    self.raw = out

    if not lat_active:
      self.prev_action.desiredCurvature = curvature
    action = get_action_from_model(out, self.prev_action, lat_action_t, long_action_t, v_ego)
    self.prev_action = action

    msg = messaging.new_message('modelV2')
    msg_sp = messaging.new_message('modelDataV2SP')
    # the model takes about 30 ms on the device, that is what gets logged, not how long this computer needed
    fill_model_msg(msg, out, action, self.publish_state, self.frame_id, self.frame_id, self.frame_id, 0.0, timestamp_eof, 0.03, True)

    desire_state = msg.modelV2.meta.desireState
    lane_change_prob = desire_state[log.Desire.laneChangeLeft] + desire_state[log.Desire.laneChangeRight]
    left_edge, right_edge = self.RELC.update_and_fill(msg.modelV2, msg_sp.modelDataV2SP, v_ego)
    self.DH.update(CS, lat_active, lane_change_prob, left_edge, right_edge)
    msg.modelV2.meta.laneChangeState = self.DH.lane_change_state
    msg.modelV2.meta.laneChangeDirection = self.DH.lane_change_direction
    msg_sp.valid = msg.valid
    msg_sp.modelDataV2SP.laneTurnDirection = self.DH.lane_turn_direction
    self.frame_id += 1
    return msg, msg_sp
