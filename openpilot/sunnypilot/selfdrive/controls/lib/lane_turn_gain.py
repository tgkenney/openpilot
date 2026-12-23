"""
Follow the model's planned path in signalled low-speed turns.

The model's steering request (action) lags its own planned path in turns. On route
c17ea97dc5472650/0000009e, just before the driver took over a failed right turn, the action was
0.003-0.025 1/m while the plan 1 s ahead was 0.036-0.076 and its tightest point within 3 s 0.093-0.141
(driver 0.110-0.163). While a lane turn desire is active, steer to the plan's curvature TURN_PLAN_LEAD
ahead when it bends further toward the signalled side than the action.

- Only the signalled direction, only plans bending more than TURN_PLAN_MIN_CURVATURE (not lane keeping),
  never past TURN_PLAN_MAX_CURVATURE, and never loosening the action.
- Full up to TURN_PLAN_SPEED_BP[0], none from TURN_PLAN_SPEED_BP[1].
- Blended in and out over ~0.5 s, so the blinker cancelling mid-unwind doesn't step the command.
- The plan curvature is low-passed (TURN_PLAN_SMOOTH_TAU): read raw it jumps frame to frame and the wheel wobbles.
- Right turns are capped at TURN_RIGHT_MAX_RATIO x the action (not below TURN_RIGHT_MIN_CAP): on route 000000b3
  right turns ran 1.5-1.9x the model and clipped the curb (rear wheels track inside); left turns keep the full plan.
- Only on the way in: once the action unwinds below TURN_EXIT_FRACTION of its peak, following fades out and the
  action steers the exit. Route 000000b4: the plan (smoothed, with the turn desire still on) stayed above
  TURN_RIGHT_MIN_CAP while the action straightened, so the wheel held ~-250 deg after the turn until the driver took over.
- clip_curvature and the car's steering limits (EPAS angle envelope, ISO lateral accel) still apply.

A fixed gain on top (Left/Right Turn Strength, 0798a46..b83f28e) was dropped after route 000000a2:
with the plan followed, the request already exceeded the EPAS angle envelope at 8-12 mph in every turn.

Curvature sign: positive = right (controls steer from -desired_curvature).
"""
import numpy as np

from openpilot.cereal import custom
from openpilot.common.realtime import DT_CTRL

TurnDirection = custom.ModelDataV2SP.TurnDirection

TURN_BLEND_RATE = 2.0              # blend units per second (0 -> 1 in 0.5 s)

TURN_PLAN_LEAD = 0.3               # s ahead on the model's planned path (0.7 turned in too early: ~2x at turn-in, same mid-turn help)
TURN_PLAN_MIN_CURVATURE = 0.02     # 1/m, a plan bending less than this is lane keeping, left alone
TURN_PLAN_MAX_CURVATURE = 0.18     # 1/m (~5.5 m radius), following the plan never pushes past this
TURN_PLAN_SPEED_BP = [5.4, 8.0]    # m/s, full up to ~12 mph, none from ~18 mph
TURN_PLAN_SPEED_V = [1.0, 0.0]
TURN_PLAN_SMOOTH_TAU = 0.3         # s, low-pass on the plan curvature (route 000000b3: raw plan jitter ~3x the action, wobbly wheel)
TURN_RIGHT_MAX_RATIO = 1.3         # right turns: follow the plan to at most 1.3x the action's curvature...
TURN_RIGHT_MIN_CAP = 0.08          # 1/m ...but always allow up to this, so a lagging action can still turn in
TURN_EXIT_FRACTION = 0.8           # once the action falls below this share of its peak in the turn, the turn is unwinding...
TURN_EXIT_MIN_PEAK = 0.04          # 1/m ...(only for a real turn: peak tighter than ~25 m radius)
TURN_EXIT_RATE = 4.0               # follow-the-plan fades out at this rate once unwinding (1 -> 0 in 0.25 s)


def plan_curvature(t, yaw_rate, vel_x, lead: float = TURN_PLAN_LEAD) -> float | None:
  """Curvature of the model's planned path `lead` seconds ahead (orientationRate.z / velocity.x, same sign
  as action.desiredCurvature). None if the plan is unusable."""
  if len(t) < 2 or len(yaw_rate) != len(t) or len(vel_x) != len(t):
    return None
  k = float(np.interp(lead, t, yaw_rate)) / max(float(np.interp(lead, t, vel_x)), 1.0)
  return k if np.isfinite(k) else None


def turn_sign(turn_direction) -> float:
  # compare with ==: a capnp enum read from a message doesn't hash like the int, so a dict lookup always misses
  if turn_direction == TurnDirection.turnLeft:
    return -1.0
  if turn_direction == TurnDirection.turnRight:
    return 1.0
  return 0.0


class LaneTurnGain:
  def __init__(self):
    self.blend = 0.0
    self.direction = 0.0  # sign of the turn being blended, held while blending out
    self.plan_k = None    # low-passed plan curvature
    self.route_k = None   # low-passed route curvature from navigation, when enabled
    self.peak = 0.0       # tightest action curvature (into the turn) in this turn
    self.exit = 0.0       # 0 -> 1 as following fades out at the turn exit

  def reset(self):
    self.blend = 0.0
    self.direction = 0.0
    self.plan_k = None
    self.route_k = None
    self.peak = 0.0
    self.exit = 0.0

  def _smooth_plan(self, plan_k: float | None) -> float | None:
    if plan_k is None:
      return self.plan_k
    if self.plan_k is None:
      self.plan_k = plan_k
    else:
      self.plan_k += DT_CTRL / (TURN_PLAN_SMOOTH_TAU + DT_CTRL) * (plan_k - self.plan_k)
    return self.plan_k

  def _smooth_route(self, route_k: float | None) -> float | None:
    if route_k is None:
      self.route_k = None
      return None
    if self.route_k is None:
      self.route_k = route_k
    else:
      self.route_k += DT_CTRL / (TURN_PLAN_SMOOTH_TAU + DT_CTRL) * (route_k - self.route_k)
    return self.route_k

  def update(self, curvature: float, v_ego: float, turn_direction, active: bool, plan_k: float | None = None,
             route_k: float | None = None) -> float:
    plan_k = self._smooth_plan(plan_k)
    route_k = self._smooth_route(route_k)
    sign = turn_sign(turn_direction) if active else 0.0
    if sign != 0.0 and sign != self.direction:
      # a new turn (or the other direction): start the blend from 0 for it
      self.direction = sign
      self.blend = 0.0
      self.peak = 0.0
      self.exit = 0.0
    target = 1.0 if sign != 0.0 else 0.0
    step = TURN_BLEND_RATE * DT_CTRL
    self.blend = float(np.clip(target, self.blend - step, self.blend + step))
    if self.blend <= 0.0:
      self.direction = 0.0
      self.peak = 0.0
      self.exit = 0.0
      return curvature

    # turn exit: the action is unwinding from its peak, so stop pulling it back toward the plan
    s_action = self.direction * curvature
    self.peak = max(self.peak, s_action)
    if self.exit > 0.0 or (self.peak >= TURN_EXIT_MIN_PEAK and s_action < TURN_EXIT_FRACTION * self.peak):
      self.exit = min(1.0, self.exit + TURN_EXIT_RATE * DT_CTRL)

    # follow the plan or navigation route curvature when it bends further into the turn than the action
    follow = self.blend * (1.0 - self.exit) * float(np.interp(v_ego, TURN_PLAN_SPEED_BP, TURN_PLAN_SPEED_V))
    refs = []
    if plan_k is not None:
      refs.append(self.direction * plan_k)
    if route_k is not None:
      refs.append(self.direction * route_k)
    if refs and follow > 0.0:
      s, p = self.direction * curvature, max(refs)
      if p > TURN_PLAN_MIN_CURVATURE and p > s:
        target = min(p, max(s, TURN_PLAN_MAX_CURVATURE))
        if self.direction > 0.0:
          target = min(target, max(s, TURN_RIGHT_MAX_RATIO * s, TURN_RIGHT_MIN_CAP))
        curvature = self.direction * (s + follow * (target - s))

    return curvature
