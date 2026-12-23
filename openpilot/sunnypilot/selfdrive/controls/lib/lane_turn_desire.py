"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.cereal import custom

from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.controls.lib.nav_turn_hints import NAV_TURN_HINTS_PARAM, parse_turn_hint

TurnDirection = custom.ModelDataV2SP.TurnDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS


class LaneTurnController:
  def __init__(self, desire_helper):
    self.DH = desire_helper
    self.turn_direction = TurnDirection.none
    self.nav_turn_direction = TurnDirection.none
    self.params = Params()
    self.lane_turn_value = float(self.params.get("LaneTurnValue", return_default=True)) * CV.MPH_TO_MS
    self.param_read_counter = 0
    self.enabled = self.params.get_bool("LaneTurnDesire")
    self.nav_enabled = self.params.get_bool(NAV_TURN_HINTS_PARAM)

  def read_params(self):
    self.enabled = self.params.get_bool("LaneTurnDesire")
    self.nav_enabled = self.params.get_bool(NAV_TURN_HINTS_PARAM)
    value = float(self.params.get("LaneTurnValue", return_default=True)) * CV.MPH_TO_MS
    self.lane_turn_value = min(float(LANE_CHANGE_SPEED_MIN), value)

  def update_params(self) -> None:
    if self.param_read_counter % 50 == 0:
      self.read_params()
    self.param_read_counter += 1

  def update_lane_turn(self, blindspot_left: bool, blindspot_right: bool, left_blinker: bool, right_blinker: bool, v_ego: float,
                       nav_instruction=None, nav_geometry=None) -> None:
    if left_blinker and not right_blinker and v_ego < self.lane_turn_value and not blindspot_left:
      self.turn_direction = TurnDirection.turnLeft
    elif right_blinker and not left_blinker and v_ego < self.lane_turn_value and not blindspot_right:
      self.turn_direction = TurnDirection.turnRight
    else:
      self.turn_direction = TurnDirection.none
    self.nav_turn_direction, _ = parse_turn_hint(nav_instruction, v_ego, self.lane_turn_value, self.nav_enabled,
                                                 geometry=nav_geometry)

  def using_navigation(self) -> bool:
    blinker_turn = self.enabled and self.turn_direction != TurnDirection.none
    return (not blinker_turn) and self.nav_enabled and self.nav_turn_direction != TurnDirection.none

  def get_turn_direction(self):
    if self.enabled and self.turn_direction != TurnDirection.none:
      return self.turn_direction
    if self.nav_enabled and self.nav_turn_direction != TurnDirection.none:
      return self.nav_turn_direction
    return TurnDirection.none
