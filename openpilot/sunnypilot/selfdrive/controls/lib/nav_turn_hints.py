"""Navigation turn hints: pre-arm low-speed turn desires from navInstruction and route geometry."""
import math
import time

import numpy as np

from openpilot.cereal import custom, log
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD
from openpilot.sunnypilot.selfdrive.controls.lib.nav_route_hints import RouteHintTracker, build_curvature_profile

TurnDirection = custom.ModelDataV2SP.TurnDirection

NAV_TURN_HINTS_PARAM = "NavTurnHints"
NAV_TURN_MAX_DISTANCE = 45.0   # m before the maneuver
NAV_TURN_PAST_DISTANCE = 10.0  # m past the maneuver (navd holds the step until about -10 m)
NAV_INSTRUCTION_STALE = 2.5    # s; navd publishes at 1 Hz, so this drops the hint soon after navigation stops
TURN_GEOMETRY_MIN_CURVATURE = 0.02  # 1/m; same threshold as LaneTurnGain's TURN_PLAN_MIN_CURVATURE
TURN_RUN_BACKTRACK = 60.0          # m behind progress to look for the turn currently being followed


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


def lane_turn_direction(instruction) -> TurnDirection:
  """Strong left/right direction from active Mapbox lane guidance, if unambiguous."""
  try:
    lanes = instruction.lanes
  except AttributeError:
    return TurnDirection.none
  active_dirs = set()
  for lane in lanes:
    if not lane.active:
      continue
    ad = lane.activeDirection
    if ad == log.NavInstruction.Direction.left:
      active_dirs.add(TurnDirection.turnLeft)
    elif ad == log.NavInstruction.Direction.right:
      active_dirs.add(TurnDirection.turnRight)
  if len(active_dirs) == 1:
    return next(iter(active_dirs))
  if len(active_dirs) > 1:
    return TurnDirection.none
  # No activeDirection: only use directions if every active lane points strongly one way.
  dirs = set()
  for lane in lanes:
    if not lane.active:
      continue
    for d in lane.directions:
      if d == log.NavInstruction.Direction.left:
        dirs.add(TurnDirection.turnLeft)
      elif d == log.NavInstruction.Direction.right:
        dirs.add(TurnDirection.turnRight)
  return next(iter(dirs)) if len(dirs) == 1 else TurnDirection.none


def _unpack_geometry(geometry) -> tuple:
  if geometry is None:
    return TurnDirection.none, math.inf
  try:
    direction, distance = geometry
    if not (direction == TurnDirection.turnLeft or direction == TurnDirection.turnRight):
      return TurnDirection.none, math.inf
    distance = float(distance)
  except (TypeError, ValueError):
    return TurnDirection.none, math.inf
  if not math.isfinite(distance) or distance < 0.0 or distance > NAV_TURN_MAX_DISTANCE:
    return TurnDirection.none, math.inf
  return direction, distance


def parse_turn_hint(instruction, v_ego: float, max_speed: float, enabled: bool, geometry=None) -> tuple:
  """Return (TurnDirection, distance) for a usable low-speed navigation turn hint.

  Only left/right/sharp turns count; slight turns, lane keeping and uturns stay with the normal model.
  Route geometry can supply or refine timing when it agrees with the instruction, and can still act
  when the 1 Hz instruction text is missing; Mapbox lane guidance fills in a missing modifier.
  """
  if not enabled or v_ego >= max_speed:
    return TurnDirection.none, math.inf

  geom_dir, geom_dist = _unpack_geometry(geometry)
  if instruction is None:
    return (geom_dir, geom_dist) if geom_dir != TurnDirection.none else (TurnDirection.none, math.inf)

  try:
    modifier = str(instruction.maneuverModifier or "").strip().lower()
    distance = float(instruction.maneuverDistance)
    if not math.isfinite(distance):
      distance = math.inf
  except (AttributeError, TypeError, ValueError):
    modifier = ""
    distance = math.inf

  instr_dir = TURN_MODIFIERS.get(modifier, TurnDirection.none)
  lane_allowed = modifier in ("", "straight", "none")
  if instr_dir == TurnDirection.none and lane_allowed:
    instr_dir = lane_turn_direction(instruction)
  instr_valid = instr_dir != TurnDirection.none and -NAV_TURN_PAST_DISTANCE <= distance <= NAV_TURN_MAX_DISTANCE

  if geom_dir != TurnDirection.none:
    geoms_agree = instr_dir == TurnDirection.none or instr_dir == geom_dir
    allow_geom = geoms_agree and (instr_dir != TurnDirection.none or lane_allowed)
    if allow_geom:
      if instr_valid and instr_dir == geom_dir:
        return geom_dir, min(distance, geom_dist)
      return geom_dir, geom_dist

  if instr_valid:
    return instr_dir, distance
  return TurnDirection.none, math.inf


class NavRouteTurnGeometry:
  """Route-geometry turn trigger, complementing the 1 Hz navInstruction distance."""

  def __init__(self, gps_location_service: str | None = None):
    self.params = Params()
    self._route_hints = RouteHintTracker(gps_location_service)
    self.frame = 0
    self.enabled = False
    self.direction = TurnDirection.none
    self.distance = math.inf
    self._profile_s = np.empty(0)
    self._profile_curvature = np.empty(0)
    self._profile_curvy = np.empty(0, dtype=bool)
    self._read_params()

  def _read_params(self) -> None:
    self.enabled = self.params.get_bool(NAV_TURN_HINTS_PARAM)

  def _set_profile(self, route) -> None:
    if route is None:
      self._profile_s = np.empty(0)
      self._profile_curvature = np.empty(0)
      self._profile_curvy = np.empty(0, dtype=bool)
      return
    self._profile_s, self._profile_curvature = build_curvature_profile(route)
    self._profile_curvy = np.abs(self._profile_curvature) >= TURN_GEOMETRY_MIN_CURVATURE

  def reset(self) -> None:
    self._route_hints.reset()
    self._profile_s = np.empty(0)
    self._profile_curvature = np.empty(0)
    self._profile_curvy = np.empty(0, dtype=bool)
    self.direction = TurnDirection.none
    self.distance = math.inf

  def _find_turn(self, progress: float) -> tuple:
    s, k, curvy = self._profile_s, self._profile_curvature, self._profile_curvy
    if not len(s):
      return TurnDirection.none, math.inf
    # Only scan the small slice around the ego, not a multi-thousand-point route profile every frame.
    lo = max(0, int(np.searchsorted(s, progress - TURN_RUN_BACKTRACK, side="left")))
    hi = int(np.searchsorted(s, progress + NAV_TURN_MAX_DISTANCE, side="right"))
    if lo >= hi:
      return TurnDirection.none, math.inf
    best_dir, best_dist = TurnDirection.none, math.inf
    i = lo
    while i < hi:
      if not curvy[i]:
        i += 1
        continue
      j = i
      while j + 1 < hi and curvy[j + 1]:
        j += 1
      start_s, end_s = float(s[i]), float(s[j])
      if end_s >= progress:
        idx = i + int(np.argmax(np.abs(k[i:j + 1])))
        direction = TurnDirection.turnRight if k[idx] > 0 else TurnDirection.turnLeft
        distance = 0.0 if start_s <= progress else start_s - progress
        if distance < best_dist:
          best_dir, best_dist = direction, distance
      i = j + 1
    return best_dir, best_dist

  def update(self, sm, now: float | None = None) -> tuple:
    self.frame += 1
    if self.frame % max(1, int(PARAMS_UPDATE_PERIOD / DT_MDL)) == 0:
      self._read_params()

    self.direction = TurnDirection.none
    self.distance = math.inf
    if not self.enabled:
      return self.direction, self.distance

    now = time.monotonic() if now is None else now
    fresh, changed = self._route_hints.update_route(sm, now)
    if changed:
      self._set_profile(self._route_hints.route)
    if not fresh or not len(self._profile_s):
      return self.direction, self.distance

    progress = self._route_hints.update_progress(sm, now)
    if progress is None:
      return self.direction, self.distance
    self.direction, self.distance = self._find_turn(progress)
    return self.direction, self.distance
