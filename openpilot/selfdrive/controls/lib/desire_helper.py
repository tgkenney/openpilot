import math

from openpilot.cereal import log, custom
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot.selfdrive.controls.lib.auto_lane_change import AutoLaneChangeController, AutoLaneChangeMode
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_desire import LaneTurnController

LaneChangeState = log.LaneChangeState
LaneChangeDirection = log.LaneChangeDirection
TurnDirection = custom.ModelDataV2SP.TurnDirection

LANE_CHANGE_SPEED_MIN = 20 * CV.MPH_TO_MS
LANE_CHANGE_TIME_MAX = 10.
LANE_CHANGE_START_TIME = 0.5

# The model only sees a turn desire on its rising edge, and forgets it ~6.5 s later,
# so a turn signalled early (approaching, waiting at a light, lining up) is dropped
# before the truck gets there. Re-send it until the truck has actually turned: wheel
# near centre, and the heading hasn't changed TURN_STARTED_HEADING toward the signal
# yet. A pulse once the truck has turned reads as a request for another turn.
# Lining up before a turn moves the wheel 75-80 deg but the heading only ~5-15 deg.
# Early in a turn the heading lags the wheel (the pulses that caused phantom turns on
# route 0000009c fired at 14-29 deg heading but 166-237 deg wheel), so the wheel limit
# is what keeps pulses out of a turn; the heading latch covers the wheel coming back
# to centre after the turn with the blinker still on.
TURN_REPULSE_MAX_ANGLE = 30.                    # deg
TURN_REPULSE_INTERVAL = 60                      # model frames (3 s), keeps the pulse well under the ~6.5 s forget time
TURN_STARTED_HEADING = math.radians(30.)        # rad, latched until the turn desire ends
TURN_STARTED_ANGLE = 150.                       # deg, a wheel this far is a real turn (lining up reaches ~80), also latched
TURN_HEADING_STEER_RATIO = 15.2                 # kinematic heading estimate (R1), a rough latch only
TURN_HEADING_WHEELBASE = 3.45                   # m
# After a completed turn (started latch tripped, then the blinker went off), a blinker
# that comes back on within TURN_COOLDOWN gets no turn desire for that whole blinker
# episode: route 2e5e/00000057 488.5 s, blinker back on 1.5 s after a right turn sent
# the truck toward the next side street. Lane changes are unaffected.
TURN_COOLDOWN = 5.                              # s

TURN_DESIRES = {
  TurnDirection.none: log.Desire.none,
  TurnDirection.turnLeft: log.Desire.turnLeft,
  TurnDirection.turnRight: log.Desire.turnRight,
}

class DesireHelper:
  def __init__(self):
    self.lane_change_state = LaneChangeState.off
    self.lane_change_direction = LaneChangeDirection.none
    self.lane_change_timer = 0.0
    self.prev_one_blinker = False
    self.prev_steering_pressed = False
    self.steering_pressed = False
    self.desire = log.Desire.none
    self.alc = AutoLaneChangeController(self)
    self.lane_turn_controller = LaneTurnController(self)
    self.lane_turn_direction = TurnDirection.none
    self.turn_frames = 0
    self.turn_repulse = 98  # set by modeld from the desire history length
    self.turn_started = False
    self.turn_heading = 0.0  # rad turned toward the signalled side since the turn desire came on
    self.turn_cooldown = 0.0  # s left in which a new blinker gets no turn desire
    self.turn_suppressed = False  # this blinker episode came on during the cooldown
    self.prev_turn_signalled = False

  @staticmethod
  def get_lane_change_direction(CS):
    return LaneChangeDirection.left if CS.leftBlinker else LaneChangeDirection.right

  def update(self, carstate, lateral_active, lane_change_prob, left_edge_detected=False, right_edge_detected=False,
             nav_instruction=None, nav_geometry=None):
    self.alc.update_params()
    self.lane_turn_controller.update_params()
    v_ego = carstate.vEgo
    one_blinker = carstate.leftBlinker != carstate.rightBlinker
    below_lane_change_speed = v_ego < LANE_CHANGE_SPEED_MIN

    # only count steering presses that start after engaging
    self.steering_pressed = lateral_active and carstate.steeringPressed and (self.steering_pressed or not self.prev_steering_pressed)
    self.prev_steering_pressed = carstate.steeringPressed

    # Lane turn controller update
    self.lane_turn_controller.update_lane_turn(blindspot_left=carstate.leftBlindspot, blindspot_right=carstate.rightBlindspot,
                                               left_blinker=carstate.leftBlinker, right_blinker=carstate.rightBlinker, v_ego=v_ego,
                                               nav_instruction=nav_instruction, nav_geometry=nav_geometry)
    self.lane_turn_direction = self.lane_turn_controller.get_turn_direction()
    nav_turn = self.lane_turn_controller.using_navigation()
    self.turn_cooldown = max(0., self.turn_cooldown - DT_MDL)
    turn_signalled = self.lane_turn_direction != TurnDirection.none
    if not turn_signalled or nav_turn:
      self.turn_suppressed = False
    elif not self.prev_turn_signalled and self.turn_cooldown > 0.:
      # A blinker coming back on right after a turn is a likely second blink; a route move may be a real next turn.
      self.turn_suppressed = True
    self.prev_turn_signalled = turn_signalled
    if self.turn_suppressed:
      self.lane_turn_direction = TurnDirection.none

    if not lateral_active or self.lane_change_timer > LANE_CHANGE_TIME_MAX or self.alc.lane_change_set_timer == AutoLaneChangeMode.OFF:
      self.lane_change_state = LaneChangeState.off
      self.lane_change_direction = LaneChangeDirection.none
      self.lane_change_timer = 0.0
    else:
      if self.lane_change_state == LaneChangeState.off and one_blinker and not self.prev_one_blinker and not below_lane_change_speed:
        self.lane_change_state = LaneChangeState.preLaneChange
        self.lane_change_timer = 0.0
        # Initialize lane change direction to prevent UI alert flicker
        self.lane_change_direction = self.get_lane_change_direction(carstate)

      elif self.lane_change_state == LaneChangeState.preLaneChange:
        # Update lane change direction
        self.lane_change_direction = self.get_lane_change_direction(carstate)

        torque_applied = self.steering_pressed and \
                         ((carstate.steeringTorque > 0 and self.lane_change_direction == LaneChangeDirection.left) or
                          (carstate.steeringTorque < 0 and self.lane_change_direction == LaneChangeDirection.right))

        blindspot_detected = ((carstate.leftBlindspot and self.lane_change_direction == LaneChangeDirection.left) or
                              (carstate.rightBlindspot and self.lane_change_direction == LaneChangeDirection.right))

        edge_detected = ((left_edge_detected and self.lane_change_direction == LaneChangeDirection.left) or
                         (right_edge_detected and self.lane_change_direction == LaneChangeDirection.right))

        self.alc.update_lane_change(blindspot_detected, edge_detected, carstate.brakePressed, torque_applied)

        if not one_blinker or below_lane_change_speed:
          self.lane_change_state = LaneChangeState.off
          self.lane_change_direction = LaneChangeDirection.none
          self.lane_change_timer = 0.0
        elif (torque_applied or self.alc.auto_lane_change_allowed) and not self.alc.lane_change_blocked:
          self.lane_change_state = LaneChangeState.laneChangeStarting
          self.lane_change_timer = 0.0

      elif self.lane_change_state == LaneChangeState.laneChangeStarting:
        self.lane_change_timer += DT_MDL

        if lane_change_prob < 0.02 and self.lane_change_timer >= LANE_CHANGE_START_TIME:
          self.lane_change_timer = 0.0
          if one_blinker:
            self.lane_change_state = LaneChangeState.preLaneChange
            self.lane_change_direction = self.get_lane_change_direction(carstate)
          else:
            self.lane_change_state = LaneChangeState.off
            self.lane_change_direction = LaneChangeDirection.none

    self.prev_one_blinker = one_blinker and lateral_active

    if self.lane_turn_direction != TurnDirection.none:
      self.turn_frames += 1
      turn_sign = 1. if self.lane_turn_direction == TurnDirection.turnLeft else -1.  # steering angle + = left
      yaw_rate = v_ego * math.tan(math.radians(carstate.steeringAngleDeg) / TURN_HEADING_STEER_RATIO) / TURN_HEADING_WHEELBASE
      self.turn_heading += turn_sign * yaw_rate * DT_MDL
      if self.turn_heading > TURN_STARTED_HEADING or abs(carstate.steeringAngleDeg) > TURN_STARTED_ANGLE:
        self.turn_started = True
      before_turn = not self.turn_started and abs(carstate.steeringAngleDeg) < TURN_REPULSE_MAX_ANGLE
      if self.turn_frames >= min(self.turn_repulse, TURN_REPULSE_INTERVAL) and before_turn:
        self.turn_frames = 0
        self.desire = log.Desire.none  # one-frame gap so the next frame is a fresh rising edge
      else:
        self.desire = TURN_DESIRES[self.lane_turn_direction]
    else:
      if self.turn_started:
        self.turn_cooldown = TURN_COOLDOWN
      self.turn_frames = 0
      self.turn_started = False
      self.turn_heading = 0.0
      self.desire = log.Desire.none
      if self.lane_change_state == LaneChangeState.laneChangeStarting:
        if self.lane_change_direction == LaneChangeDirection.left:
          self.desire = log.Desire.laneChangeLeft
        elif self.lane_change_direction == LaneChangeDirection.right:
          self.desire = log.Desire.laneChangeRight

    self.alc.update_state()
