"""Route-derived hints for longitudinal and lateral control.

Speed hints: when navigation has an active route and the driver is following it,
look ahead along navRoute and cap the cruise target speed ahead of curves so the
car slows before the curve instead of reacting to it.

Steering hints: expose the signed curvature of the route a short time ahead for
the low-speed turn controller, so it has a map-based reference for turns the
camera can no longer see.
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
NAV_STEERING_HINTS_PARAM = "NavRouteSteeringHints"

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
MIN_STEERING_CURVATURE = 0.005  # 1/m; below this a steering hint is not active
STEERING_LOOKAHEAD_TIME = 0.4   # s ahead to read the route curvature
STEERING_MIN_LOOKAHEAD = 4.0    # m
STEERING_UPDATE_STRIDE = 5      # controlsd calls at 100 Hz; refresh route progress/interpolation at ~20 Hz


def wrap_angle(angle: np.ndarray) -> np.ndarray:
  return (angle + np.pi) % (2.0 * np.pi) - np.pi


def build_curvature_profile(route: np.ndarray, step: float = CURVE_STEP, window: float = CURVE_WINDOW) -> tuple[np.ndarray, np.ndarray]:
  """Return (distance_along_route, signed_curvature) samples for a (lon, lat) polyline.

  Sign matches controls / LaneTurnGain: positive = right turn, negative = left turn.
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
  # The two chords' directions are the tangents at the midpoints of the halves, half a window apart.
  # Heading increases left (CCW east/north), so negate to get positive = right.
  arc = np.maximum(0.5 * (len_in + len_out), 1e-6)
  curvature[valid] = -wrap_angle(h_out - h_in)[valid] / arc[valid]
  return s, curvature


def build_curve_speed_profile(route: np.ndarray, step: float = CURVE_STEP, window: float = CURVE_WINDOW) -> tuple[np.ndarray, np.ndarray]:
  """Return (distance_along_route, curve_speed) samples for a (lon, lat) polyline.

  curve_speed is the speed corresponding to MAX_LAT_ACCEL through the local curvature,
  or inf on straight stretches.
  """
  s, curvature = build_curvature_profile(route, step=step, window=window)
  if not len(s):
    return s, np.empty(0)
  v_curve = np.full_like(s, np.inf)
  curvy = np.abs(curvature) > MIN_CURVATURE
  v_curve[curvy] = np.sqrt(MAX_LAT_ACCEL / np.abs(curvature[curvy]))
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


class RouteHintTracker:
  """Tracks navRoute + GPS progress with the safety gates shared by route hints."""

  def __init__(self, gps_location_service: str | None = None):
    self.gps_location_service = gps_location_service
    self._route: np.ndarray | None = None
    self._tracker: RouteTracker | None = None
    self._route_updated_at = 0.0
    self._last_nav_time = 0

  @property
  def route(self) -> np.ndarray | None:
    return self._route

  @property
  def tracker(self) -> RouteTracker | None:
    return self._tracker

  def set_route(self, route: np.ndarray | None) -> bool:
    """Store a new route; returns True when the route actually changed."""
    if route is not None:
      route = np.asarray(route, dtype=np.float64)
      if route.ndim != 2 or len(route) < 2 or route.shape[1] != 2 or not np.isfinite(route).all():
        route = None
    if route is not None and self._route is not None and np.array_equal(route, self._route):
      return False  # periodic navRoute resend: keep route progress and derived profiles
    self._route = route
    self._tracker = RouteTracker(route) if route is not None else None
    return True

  def reset(self) -> None:
    self._route = None
    self._tracker = None
    self._route_updated_at = 0.0
    self._last_nav_time = 0

  def update_route(self, sm, now: float) -> tuple[bool, bool]:
    """Read navRoute if new and time it out; returns (route_fresh, route_changed)."""
    updated = getattr(sm, "updated", None)
    try:
      route_updated = bool(updated and updated.get("navRoute", False))
    except AttributeError:
      route_updated = False
    # logMonoTime survives SubMaster.update() calls where the polled service didn't update.
    log_times = getattr(sm, "logMonoTime", None)
    if isinstance(log_times, dict):
      nav_time = log_times.get("navRoute", 0)
      if nav_time and nav_time != self._last_nav_time:
        self._last_nav_time = nav_time
        route_updated = True

    changed = False
    if route_updated:
      route = None
      try:
        coords = sm["navRoute"].coordinates
        route = np.array([(c.longitude, c.latitude) for c in coords], dtype=np.float64).reshape((-1, 2))
        if len(route) < 2 or not np.isfinite(route).all():
          route = None
      except (AttributeError, KeyError, TypeError, ValueError):
        route = None
      changed = self.set_route(route)
      self._route_updated_at = now

    fresh = self._route is not None and self._tracker is not None
    if fresh and now - self._route_updated_at > ROUTE_TIMEOUT:
      self.set_route(None)
      fresh = False
      changed = True
    return fresh, changed

  def update_progress(self, sm, now: float) -> float | None:
    """Project a fresh, on-route GPS fix onto the route; None when unusable."""
    if self._tracker is None or not self.gps_location_service:
      return None
    try:
      gps = sm[self.gps_location_service]
    except (KeyError, TypeError):
      return None
    if not getattr(gps, "hasFix", True):
      return None
    lat, lon = float(gps.latitude), float(gps.longitude)
    if not (math.isfinite(lat) and math.isfinite(lon)):
      return None
    recv_time = getattr(sm, "recv_time", None)
    if isinstance(recv_time, dict):
      gps_recv = recv_time.get(self.gps_location_service)
      if gps_recv is not None and now - gps_recv > 2.0:
        return None
    try:
      snapped_lon, snapped_lat, _ = self._tracker.snap(lon, lat)
    except (ValueError, TypeError):
      return None
    off_route = math.hypot((snapped_lon - lon) * math.cos(math.radians(lat)), snapped_lat - lat) * METERS_PER_DEGREE
    if off_route > MAX_OFF_ROUTE:
      return None
    progress = self._tracker.progress
    return progress if math.isfinite(progress) else None


class NavRouteSpeedHints:
  """Longitudinal speed target derived from the active navigation route."""

  def __init__(self, gps_location_service: str | None = None):
    self.params = Params()
    self._route_hints = RouteHintTracker(gps_location_service)
    self.frame = 0
    self.enabled = False
    self.is_enabled = False
    self.is_active = False
    self.v_target = 0.0
    self.output_v_target = V_CRUISE_UNSET
    self.output_a_target = 0.0
    self._profile_s = np.empty(0)
    self._profile_v_curve = np.empty(0)
    self._read_params()

  def _read_params(self) -> None:
    self.enabled = self.params.get_bool(NAV_ROUTE_HINTS_PARAM)

  def _set_profile(self, route: np.ndarray | None) -> None:
    if route is None:
      self._profile_s = np.empty(0)
      self._profile_v_curve = np.empty(0)
      return
    self._profile_s, self._profile_v_curve = build_curve_speed_profile(route)

  def reset(self) -> None:
    self._route_hints.reset()
    self._profile_s = np.empty(0)
    self._profile_v_curve = np.empty(0)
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
    fresh, changed = self._route_hints.update_route(sm, now)
    if changed:
      self._set_profile(self._route_hints.route)
    if not fresh or not len(self._profile_s):
      return
    if not long_enabled or long_override:
      return

    progress = self._route_hints.update_progress(sm, now)
    if progress is None:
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


class NavRouteSteeringHints:
  """Signed route curvature a short time ahead for low-speed turn steering."""

  def __init__(self, gps_location_service: str | None = None):
    self.params = Params()
    self._route_hints = RouteHintTracker(gps_location_service)
    self.frame = 0
    self.enabled = False
    self.is_enabled = False
    self.is_active = False
    self.output_curvature = 0.0
    self._profile_s = np.empty(0)
    self._profile_curvature = np.empty(0)
    self._next_update_frame = 0
    self._read_params()

  def _read_params(self) -> None:
    self.enabled = self.params.get_bool(NAV_STEERING_HINTS_PARAM)

  def _set_profile(self, route: np.ndarray | None) -> None:
    if route is None:
      self._profile_s = np.empty(0)
      self._profile_curvature = np.empty(0)
      return
    self._profile_s, self._profile_curvature = build_curvature_profile(route)

  def reset(self) -> None:
    self._route_hints.reset()
    self._profile_s = np.empty(0)
    self._profile_curvature = np.empty(0)
    self.is_active = False
    self.output_curvature = 0.0
    self._next_update_frame = 0

  def update(self, sm, v_ego: float, lat_active: bool, now: float | None = None) -> None:
    self.frame += 1
    if self.frame % max(1, int(PARAMS_UPDATE_PERIOD / DT_MDL)) == 0:
      self._read_params()

    self.is_enabled = self.enabled
    if not self.enabled or not lat_active or not math.isfinite(v_ego):
      self.is_active = False
      self.output_curvature = 0.0
      self._next_update_frame = 0
      return
    if self.frame < self._next_update_frame:
      return
    self._next_update_frame = self.frame + STEERING_UPDATE_STRIDE
    self.is_active = False
    self.output_curvature = 0.0

    now = time.monotonic() if now is None else now
    fresh, changed = self._route_hints.update_route(sm, now)
    if changed:
      self._set_profile(self._route_hints.route)
    if not fresh or not len(self._profile_s):
      return

    progress = self._route_hints.update_progress(sm, now)
    if progress is None:
      return
    lookahead = max(STEERING_MIN_LOOKAHEAD, max(v_ego, 0.0) * STEERING_LOOKAHEAD_TIME)
    curvature = float(np.interp(progress + lookahead, self._profile_s, self._profile_curvature))
    if not math.isfinite(curvature):
      return
    self.output_curvature = curvature
    self.is_active = abs(curvature) > MIN_STEERING_CURVATURE
