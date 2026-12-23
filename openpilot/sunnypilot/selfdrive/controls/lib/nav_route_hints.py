"""Route-derived speed hints for longitudinal planning.

When navigation has an active route and the driver is following it, look ahead
along navRoute and cap the cruise target speed ahead of curves so the car slows
before the curve instead of reacting to it. This only provides a speed target
for the longitudinal planner; it does not touch lateral control.
"""
import math
import time

import numpy as np

from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE, RouteTracker, cumulative_distance, local_meters
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD

NAV_ROUTE_HINTS_PARAM = "NavRouteSpeedHints"

# Tuning. Keep these conservative: a route hint should feel like gentle anticipation, not sudden braking.
MAX_LAT_ACCEL = 1.8         # m/s^2 lateral acceleration target through curves
BRAKE_DECEL = 0.5           # m/s^2 assumed deceleration when planning when to start slowing
CURVE_STEP = 4.0            # m spacing of the route curvature profile
CURVE_WINDOW = 20.0         # m chord used to estimate heading change / curvature
MIN_CURVE_SPEED = 4.0       # m/s lower bound for sharp corners
LOOKAHEAD_MAX = 1200.0      # m curves farther than this cannot constrain normal highway speeds
ROUTE_TIMEOUT = 15.0        # s without a navRoute resend -> assume navigation stopped
MAX_OFF_ROUTE = 35.0        # m GPS distance from the route -> ignore an unmatched route
MIN_ROUTE_LENGTH = 8.0      # m
MIN_CURVATURE = 1e-5        # 1/m; below this treat as straight


def wrap_angle(angle: np.ndarray) -> np.ndarray:
  return (angle + np.pi) % (2.0 * np.pi) - np.pi


def build_curve_speed_profile(route: np.ndarray, step: float = CURVE_STEP, window: float = CURVE_WINDOW) -> tuple[np.ndarray, np.ndarray]:
  """Return (distance_along_route, curve_speed) samples for a (lon, lat) polyline.

  curve_speed is the speed corresponding to MAX_LAT_ACCEL through the local curvature,
  or inf on straight stretches.
  """
  route = np.asarray(route, dtype=np.float64)
  if route.ndim != 2 or len(route) < 2 or route.shape[1] != 2:
    return np.empty(0), np.empty(0)

  s_raw = cumulative_distance(route)
  total = float(s_raw[-1])
  if not math.isfinite(total) or total < MIN_ROUTE_LENGTH:
    return np.empty(0), np.empty(0)

  # Sample the polyline at a fixed spacing, then compare chord directions on either side of each sample.
  s = np.arange(0.0, total + step * 0.5, step)
  if s[-1] < total:
    s = np.append(s, total)
  path = local_meters(route, route[0])
  x = np.interp(s, s_raw, path[:, 0])
  y = np.interp(s, s_raw, path[:, 1])
  half = window / 2.0
  x_lo = np.interp(s - half, s, x)
  y_lo = np.interp(s - half, s, y)
  x_hi = np.interp(s + half, s, x)
  y_hi = np.interp(s + half, s, y)

  dx_in, dy_in = x - x_lo, y - y_lo
  dx_out, dy_out = x_hi - x, y_hi - y
  len_in = np.hypot(dx_in, dy_in)
  len_out = np.hypot(dx_out, dy_out)
  valid = (len_in > 0.1) & (len_out > 0.1)

  curvature = np.zeros_like(s)
  h_in = np.arctan2(dy_in, dx_in)
  h_out = np.arctan2(dy_out, dx_out)
  dtheta = np.abs(wrap_angle(h_out - h_in))
  # The two chords' directions are the tangents at the midpoints of the halves, half a window apart.
  arc = np.maximum(0.5 * (len_in + len_out), 1e-6)
  curvature[valid] = dtheta[valid] / arc[valid]

  v_curve = np.full_like(s, np.inf)
  curvy = curvature > MIN_CURVATURE
  v_curve[curvy] = np.sqrt(MAX_LAT_ACCEL / curvature[curvy])
  v_curve = np.maximum(v_curve, MIN_CURVE_SPEED)
  return s, v_curve


def required_speed(s: np.ndarray, v_curve: np.ndarray, progress: float, lookahead: float = LOOKAHEAD_MAX) -> float:
  """The speed allowed at progress so the car can slow to each upcoming curve speed."""
  if len(s) == 0:
    return math.inf
  lo = int(np.searchsorted(s, progress, side="left"))
  hi = int(np.searchsorted(s, progress + lookahead, side="right"))
  if lo >= hi:
    return math.inf
  vc = v_curve[lo:hi]
  finite = np.isfinite(vc)
  if not np.any(finite):
    return math.inf
  dist = s[lo:hi][finite] - progress
  allowed = np.sqrt(vc[finite] ** 2 + 2.0 * BRAKE_DECEL * np.maximum(dist, 0.0))
  return float(np.min(allowed))


class NavRouteSpeedHints:
  """Longitudinal speed target derived from the active navigation route."""

  def __init__(self, gps_location_service: str | None = None):
    self.params = Params()
    self.gps_location_service = gps_location_service
    self.frame = 0
    self.enabled = False
    self.is_enabled = False
    self.is_active = False
    self.v_target = 0.0
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.0

    self._route: np.ndarray | None = None
    self._tracker: RouteTracker | None = None
    self._profile_s = np.empty(0)
    self._profile_v_curve = np.empty(0)
    self._route_updated_at = 0.0
    self._last_nav_time = 0
    self._read_params()

  def _read_params(self) -> None:
    self.enabled = self.params.get_bool(NAV_ROUTE_HINTS_PARAM)

  def _set_route(self, route: np.ndarray | None) -> None:
    if route is not None and self._route is not None and np.array_equal(route, self._route):
      return  # periodic navRoute resend: keep the profile and route progress
    self._route = route
    if route is None or len(route) < 2:
      self._route = None
      self._tracker = None
      self._profile_s = np.empty(0)
      self._profile_v_curve = np.empty(0)
      return
    self._tracker = RouteTracker(route)
    self._profile_s, self._profile_v_curve = build_curve_speed_profile(route)

  def reset(self) -> None:
    self._route = None
    self._tracker = None
    self._profile_s = np.empty(0)
    self._profile_v_curve = np.empty(0)
    self._route_updated_at = 0.0
    self._last_nav_time = 0
    self.is_active = False
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.0

  def update(self, sm, v_ego: float, a_ego: float, v_cruise: float,
             long_enabled: bool, long_override: bool, now: float | None = None) -> None:
    self.frame += 1
    if self.frame % max(1, int(PARAMS_UPDATE_PERIOD / DT_MDL)) == 0:
      self._read_params()

    self.is_enabled = self.enabled
    self.is_active = False
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = a_ego
    if not self.enabled or not math.isfinite(v_cruise) or v_cruise <= 0:
      return

    now = time.monotonic() if now is None else now
    updated = getattr(sm, "updated", None)
    try:
      route_updated = bool(updated and updated.get("navRoute", False))
    except AttributeError:
      route_updated = False
    # logMonoTime survives SubMaster.update() calls where modelV2 (the polled service) didn't update.
    log_times = getattr(sm, "logMonoTime", None)
    if isinstance(log_times, dict):
      nav_time = log_times.get("navRoute", 0)
      if nav_time and nav_time != self._last_nav_time:
        self._last_nav_time = nav_time
        route_updated = True
    if route_updated:
      try:
        coords = sm["navRoute"].coordinates
        route = np.array([(c.longitude, c.latitude) for c in coords], dtype=np.float64).reshape((-1, 2))
        if len(route) < 2 or not np.isfinite(route).all():
          route = None
      except (AttributeError, KeyError, TypeError, ValueError):
        route = None
      self._set_route(route)
      self._route_updated_at = now

    if self._route is None or self._tracker is None or not len(self._profile_s):
      return
    if now - self._route_updated_at > ROUTE_TIMEOUT:
      self._set_route(None)
      return
    if not long_enabled or long_override or not self.gps_location_service:
      return

    try:
      gps = sm[self.gps_location_service]
    except (KeyError, TypeError):
      return
    if not getattr(gps, "hasFix", True):
      return
    lat, lon = float(gps.latitude), float(gps.longitude)
    if not (math.isfinite(lat) and math.isfinite(lon)):
      return
    recv_time = getattr(sm, "recv_time", None)
    if isinstance(recv_time, dict):
      gps_recv = recv_time.get(self.gps_location_service)
      if gps_recv is not None and now - gps_recv > 2.0:
        return

    try:
      snapped_lon, snapped_lat, _ = self._tracker.snap(lon, lat)
    except (ValueError, TypeError):
      return
    off_route = math.hypot((snapped_lon - lon) * math.cos(math.radians(lat)), snapped_lat - lat) * METERS_PER_DEGREE
    if off_route > MAX_OFF_ROUTE:
      return
    progress = self._tracker.progress
    if not math.isfinite(progress):
      return

    v_target = required_speed(self._profile_s, self._profile_v_curve, progress)
    if not math.isfinite(v_target):
      return
    v_target = max(MIN_CURVE_SPEED, v_target)
    if v_target >= v_cruise - 0.05:
      return

    self.v_target = v_target
    self.is_active = True
    self.output_v_target = v_target
