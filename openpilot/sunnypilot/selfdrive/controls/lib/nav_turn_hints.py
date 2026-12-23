"""Navigation turn hints: pre-arm low-speed turn desires from navInstruction."""
import math
import time

from openpilot.cereal import custom

TurnDirection = custom.ModelDataV2SP.TurnDirection

NAV_TURN_HINTS_PARAM = "NavTurnHints"
NAV_TURN_MAX_DISTANCE = 45.0   # m before the maneuver
NAV_TURN_PAST_DISTANCE = 10.0  # m past the maneuver (navd holds the step until about -10 m)
NAV_INSTRUCTION_STALE = 2.5    # s; navd publishes at 1 Hz, so this drops the hint soon after navigation stops


def fresh_nav_instruction(sm, now: float | None = None, timeout: float = NAV_INSTRUCTION_STALE):
  """The latest valid navInstruction if navigation is still publishing it, else None."""
  seen = getattr(sm, "seen", {})
  valid = getattr(sm, "valid", {})
  recv_time = getattr(sm, "recv_time", {})
  if not seen.get("navInstruction") or not valid.get("navInstruction"):
    return None
  received = recv_time.get("navInstruction", 0.0)
  now = time.monotonic() if now is None else now
  if now - received > timeout:
    return None
  return sm["navInstruction"]

TURN_MODIFIERS = {
  "left": TurnDirection.turnLeft,
  "sharp left": TurnDirection.turnLeft,
  "right": TurnDirection.turnRight,
  "sharp right": TurnDirection.turnRight,
}


def parse_turn_hint(instruction, v_ego: float, max_speed: float, enabled: bool) -> tuple:
  """Return (TurnDirection, distance) for a usable low-speed navigation turn hint.

  Only left/right/sharp turns count; slight turns, lane keeping and uturns stay with the normal model.
  """
  if not enabled or instruction is None or v_ego >= max_speed:
    return TurnDirection.none, math.inf
  try:
    modifier = str(instruction.maneuverModifier or "").strip().lower()
    distance = float(instruction.maneuverDistance)
  except (AttributeError, TypeError, ValueError):
    return TurnDirection.none, math.inf
  direction = TURN_MODIFIERS.get(modifier, TurnDirection.none)
  if direction == TurnDirection.none or not math.isfinite(distance):
    return TurnDirection.none, math.inf
  if -NAV_TURN_PAST_DISTANCE <= distance <= NAV_TURN_MAX_DISTANCE:
    return direction, distance
  return TurnDirection.none, math.inf
