from types import SimpleNamespace

import numpy as np

from openpilot.cereal import custom, log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.controls.lib.desire_helper import DesireHelper
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeMode
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController
from openpilot.sunnypilot.selfdrive.controls.lib.nav_turn_hints import (
  NAV_TURN_HINTS_PARAM,
  NAV_TURN_MAX_DISTANCE,
  NAV_TURN_PAST_DISTANCE,
  NavRouteTurnGeometry,
  fresh_nav_instruction,
  parse_turn_hint,
)

TurnDirection = custom.ModelDataV2SP.TurnDirection


def instruction(modifier="left", distance=20.0, lanes=()):
  return SimpleNamespace(maneuverModifier=modifier, maneuverDistance=distance, lanes=lanes)


def lane(active=True, active_direction=log.NavInstruction.Direction.none, directions=()):
  return SimpleNamespace(active=active, activeDirection=active_direction, directions=directions)


class DummyCarState:
  def __init__(self, vEgo=5.0, leftBlinker=False, rightBlinker=False, steeringAngleDeg=0.0):
    self.vEgo = vEgo
    self.leftBlinker = leftBlinker
    self.rightBlinker = rightBlinker
    self.leftBlindspot = False
    self.rightBlindspot = False
    self.steeringPressed = False
    self.steeringTorque = 0
    self.brakePressed = False
    self.steeringAngleDeg = steeringAngleDeg


class TestParseTurnHint(OpenpilotTestCase):
  def test_left_right_and_sharp_modifiers(self):
    assert parse_turn_hint(instruction("left", 20.0), 5.0, 8.5, True) == (TurnDirection.turnLeft, 20.0)
    assert parse_turn_hint(instruction("sharp right", 10.0), 5.0, 8.5, True) == (TurnDirection.turnRight, 10.0)
    assert parse_turn_hint(instruction("RIGHT", 0.0), 5.0, 8.5, True) == (TurnDirection.turnRight, 0.0)

  def test_ignores_slight_straight_uturn_and_bad_distance(self):
    for modifier in ("slight left", "slight right", "straight", "uturn", "", None):
      assert parse_turn_hint(instruction(modifier, 20.0), 5.0, 8.5, True)[0] == TurnDirection.none
    assert parse_turn_hint(instruction("left", NAV_TURN_MAX_DISTANCE + 1.0), 5.0, 8.5, True)[0] == TurnDirection.none
    assert parse_turn_hint(instruction("left", -(NAV_TURN_PAST_DISTANCE + 1.0)), 5.0, 8.5, True)[0] == TurnDirection.none
    assert parse_turn_hint(instruction("left", float("nan")), 5.0, 8.5, True)[0] == TurnDirection.none

  def test_distance_window_speed_and_toggle(self):
    assert parse_turn_hint(instruction("left", NAV_TURN_MAX_DISTANCE), 5.0, 8.5, True)[0] == TurnDirection.turnLeft
    assert parse_turn_hint(instruction("left", -NAV_TURN_PAST_DISTANCE), 5.0, 8.5, True)[0] == TurnDirection.turnLeft
    assert parse_turn_hint(instruction("left", 20.0), 8.5, 8.5, True)[0] == TurnDirection.none
    assert parse_turn_hint(instruction("left", 20.0), 5.0, 8.5, False)[0] == TurnDirection.none
    assert parse_turn_hint(None, 5.0, 8.5, True)[0] == TurnDirection.none

  def test_lane_guidance_fallback_and_precedence(self):
    left_lane = lane(active_direction=log.NavInstruction.Direction.left)
    right_lane = lane(active_direction=log.NavInstruction.Direction.right)
    assert parse_turn_hint(instruction("straight", 20.0, (left_lane,)), 5.0, 8.5, True)[0] == TurnDirection.turnLeft
    assert parse_turn_hint(instruction("", 20.0, (right_lane,)), 5.0, 8.5, True)[0] == TurnDirection.turnRight
    # An explicit modifier wins over a conflicting lane arrow.
    assert parse_turn_hint(instruction("right", 20.0, (left_lane,)), 5.0, 8.5, True)[0] == TurnDirection.turnRight
    # Ambiguous active lanes are ignored.
    assert parse_turn_hint(instruction("straight", 20.0, (left_lane, right_lane)), 5.0, 8.5, True)[0] == TurnDirection.none

  def test_geometry_timing_and_agreement(self):
    # Geometry can trigger earlier than the 1 Hz instruction distance.
    assert parse_turn_hint(instruction("left", 60.0), 5.0, 8.5, True, geometry=(TurnDirection.turnLeft, 30.0)) == (TurnDirection.turnLeft, 30.0)
    # Or fill in missing instruction text.
    assert parse_turn_hint(None, 5.0, 8.5, True, geometry=(TurnDirection.turnRight, 10.0)) == (TurnDirection.turnRight, 10.0)
    # When they agree, use the closer timing.
    assert parse_turn_hint(instruction("left", 20.0), 5.0, 8.5, True, geometry=(TurnDirection.turnLeft, 5.0)) == (TurnDirection.turnLeft, 5.0)
    # Conflicting geometry is ignored.
    assert parse_turn_hint(instruction("left", 60.0), 5.0, 8.5, True, geometry=(TurnDirection.turnRight, 20.0))[0] == TurnDirection.none
    # Slight turns do not let geometry override the modifier.
    assert parse_turn_hint(instruction("slight left", 20.0), 5.0, 8.5, True, geometry=(TurnDirection.turnLeft, 5.0))[0] == TurnDirection.none
    # Geometry is ignored when the feature is off.
    assert parse_turn_hint(None, 5.0, 8.5, False, geometry=(TurnDirection.turnLeft, 5.0))[0] == TurnDirection.none


class TestFreshInstruction(OpenpilotTestCase):
  def test_freshness_and_validity(self):
    msg = instruction("left", 20.0)

    class SM:
      def __init__(self):
        self.seen = {"navInstruction": True}
        self.valid = {"navInstruction": True}
        self.recv_time = {"navInstruction": 100.0}

      def __getitem__(self, key):
        return msg

    sm = SM()
    assert fresh_nav_instruction(sm, now=101.0) is msg
    assert fresh_nav_instruction(sm, now=103.0) is None
    sm.valid["navInstruction"] = False
    assert fresh_nav_instruction(sm, now=101.0) is None
    sm.valid["navInstruction"] = True
    sm.seen["navInstruction"] = False
    assert fresh_nav_instruction(sm, now=101.0) is None


class TestRouteTurnGeometry(OpenpilotTestCase):
  def setup_method(self):
    params = Params()
    params.put_bool(NAV_TURN_HINTS_PARAM, True, block=True)

  @staticmethod
  def _route():
    radius = 30.0
    t = np.linspace(0.0, np.pi / 2.0, 40)
    x = radius - radius * np.cos(t)
    y = radius * np.sin(t)
    return np.column_stack((x / METERS_PER_DEGREE, y / METERS_PER_DEGREE))

  class SM:
    def __init__(self, route):
      self.messages = {
        "navRoute": SimpleNamespace(coordinates=[SimpleNamespace(longitude=float(lon), latitude=float(lat)) for lon, lat in route]),
        "gpsLocationExternal": SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0),
      }
      self.updated = {"navRoute": True}
      self.recv_time = {"gpsLocationExternal": 100.0}

    def __getitem__(self, key):
      return self.messages[key]

  def test_geometry_hint_tracks_route_and_toggle(self):
    geometry = NavRouteTurnGeometry("gpsLocationExternal")
    geometry.enabled = True
    sm = self.SM(self._route())
    direction, distance = geometry.update(sm, now=100.0)
    assert direction == TurnDirection.turnRight
    assert 0.0 <= distance <= NAV_TURN_MAX_DISTANCE

    # Toggle off: no output and no work.
    geometry.enabled = False
    assert geometry.update(sm, now=101.0) == (TurnDirection.none, float("inf"))


class TestTurnHintController(OpenpilotTestCase):
  def setup_method(self):
    params = Params()
    params.put_bool("NavTurnHints", True, block=True)
    params.put_bool("LaneTurnDesire", False, block=True)
    params.put("LaneTurnValue", 20.0, block=True)
    self.params = params

  def test_nav_hint_without_blinker(self):
    controller = LaneTurnController(SimpleNamespace())
    controller.update_lane_turn(False, False, False, False, 5.0, nav_instruction=instruction("left", 20.0))
    assert controller.get_turn_direction() == TurnDirection.turnLeft
    assert controller.using_navigation()

    controller.update_lane_turn(False, False, False, False, 9.0, nav_instruction=instruction("left", 20.0))
    assert controller.get_turn_direction() == TurnDirection.none

    controller.update_lane_turn(False, False, False, False, 5.0, nav_instruction=None)
    assert controller.get_turn_direction() == TurnDirection.none

    # Route geometry can drive the nav direction when the instruction text is missing.
    controller.update_lane_turn(False, False, False, False, 5.0, nav_instruction=None,
                                nav_geometry=(TurnDirection.turnRight, 12.0))
    assert controller.get_turn_direction() == TurnDirection.turnRight

    controller.nav_enabled = False
    controller.update_lane_turn(False, False, False, False, 5.0, nav_instruction=None,
                                nav_geometry=(TurnDirection.turnRight, 12.0))
    assert controller.get_turn_direction() == TurnDirection.none

  def test_blinker_takes_precedence_when_lane_turn_desire_enabled(self):
    self.params.put_bool("LaneTurnDesire", True, block=True)
    controller = LaneTurnController(SimpleNamespace())
    controller.read_params()
    controller.update_lane_turn(False, False, True, False, 5.0, nav_instruction=instruction("right", 20.0))
    assert controller.get_turn_direction() == TurnDirection.turnLeft
    assert not controller.using_navigation()

    controller.update_lane_turn(False, False, False, False, 5.0, nav_instruction=instruction("right", 20.0))
    assert controller.get_turn_direction() == TurnDirection.turnRight
    assert controller.using_navigation()


class TestDesireHelperNavHints(OpenpilotTestCase):
  def setup_method(self):
    params = Params()
    params.put_bool("NavTurnHints", True, block=True)
    params.put_bool("LaneTurnDesire", False, block=True)
    params.put("LaneTurnValue", 20.0, block=True)

  def test_nav_hint_sets_turn_desire(self):
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    cs = DummyCarState(vEgo=5.0)
    for _ in range(3):
      dh.update(cs, True, 0.0, nav_instruction=instruction("left", 20.0))
    assert dh.lane_turn_direction == TurnDirection.turnLeft
    assert dh.desire == log.Desire.turnLeft

    dh.update(cs, True, 0.0, nav_instruction=None)
    assert dh.lane_turn_direction == TurnDirection.none
    assert dh.desire == log.Desire.none

  def test_successive_nav_turns_are_not_suppressed_by_blinker_cooldown(self):
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    turning = DummyCarState(vEgo=5.0, steeringAngleDeg=-200.0)
    for _ in range(10):
      dh.update(turning, True, 0.0, nav_instruction=instruction("right", 10.0))
    assert dh.turn_started
    assert dh.desire == log.Desire.turnRight

    dh.update(DummyCarState(vEgo=5.0), True, 0.0, nav_instruction=None)
    assert dh.desire == log.Desire.none
    assert dh.turn_cooldown > 0.0

    dh.update(DummyCarState(vEgo=5.0), True, 0.0, nav_instruction=instruction("left", 20.0))
    assert dh.lane_turn_direction == TurnDirection.turnLeft
    assert dh.desire == log.Desire.turnLeft

  def test_nav_hint_clears_blinker_cooldown_suppression(self):
    params = Params()
    params.put_bool("LaneTurnDesire", True, block=True)
    dh = DesireHelper()
    dh.alc.lane_change_set_timer = AutoLaneChangeMode.NUDGE
    turning = DummyCarState(vEgo=5.0, rightBlinker=True, steeringAngleDeg=-200.0)
    for _ in range(10):
      dh.update(turning, True, 0.0)
    assert dh.turn_started
    # Blinker off ends the turn and starts the cooldown.
    dh.update(DummyCarState(vEgo=5.0), True, 0.0)
    assert dh.turn_cooldown > 0.0
    # Blinker back on within the cooldown is suppressed.
    dh.update(DummyCarState(vEgo=5.0, rightBlinker=True), True, 0.0)
    assert dh.turn_suppressed and dh.lane_turn_direction == TurnDirection.none
    # A navigation turn hint starts while the blinker is off and must not be suppressed by the blinker cooldown.
    dh.update(DummyCarState(vEgo=5.0), True, 0.0, nav_instruction=instruction("left", 20.0))
    assert not dh.turn_suppressed
    assert dh.lane_turn_direction == TurnDirection.turnLeft
    assert dh.desire == log.Desire.turnLeft
