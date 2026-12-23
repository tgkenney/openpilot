import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.cruise import V_CRUISE_UNSET
from openpilot.selfdrive.navigation.route import METERS_PER_DEGREE
from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP, LongitudinalPlanSource
from openpilot.sunnypilot.selfdrive.controls.lib.nav_route_hints import (
  MAX_OFF_ROUTE,
  NAV_ROUTE_HINTS_PARAM,
  NAV_STEERING_HINTS_PARAM,
  ROUTE_TIMEOUT,
  NavRouteSpeedHints,
  NavRouteSteeringHints,
  build_curvature_profile,
  build_curve_speed_profile,
  required_speed,
)


def straight_route(length_m=400.0, step_m=5.0):
  """(lon, lat) points heading north from the equator."""
  y = np.arange(0.0, length_m + step_m, step_m)
  return np.column_stack((np.zeros_like(y), y / METERS_PER_DEGREE))


def curve_route(approach_m=150.0, radius=60.0, step_m=5.0):
  """Straight north, then a 90-degree right-hand arc of radius `radius`."""
  ys = np.arange(0.0, approach_m, step_m)
  xs = np.zeros_like(ys)
  t = np.linspace(0.0, np.pi / 2.0, 40)
  arc_x = radius - radius * np.cos(t)
  arc_y = approach_m + radius * np.sin(t)
  x = np.r_[xs, arc_x]
  y = np.r_[ys, arc_y]
  return np.column_stack((x / METERS_PER_DEGREE, y / METERS_PER_DEGREE))


def route_msg(route):
  return SimpleNamespace(coordinates=[SimpleNamespace(longitude=float(lon), latitude=float(lat)) for lon, lat in route])


class FakeSM:
  def __init__(self, route=None, gps=None, updated_nav=False, recv_time=None):
    self.messages = {
      "navRoute": route_msg([] if route is None else route),
      "gpsLocationExternal": gps or SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0),
      "carState": SimpleNamespace(vCruiseCluster=50.0),
      "carControl": SimpleNamespace(enabled=True, cruiseControl=SimpleNamespace(override=False)),
    }
    self.updated = {"navRoute": updated_nav}
    self.recv_time = {"gpsLocationExternal": 100.0} if recv_time is None else recv_time

  def __getitem__(self, key):
    return self.messages[key]


def make_hints():
  hints = NavRouteSpeedHints("gpsLocationExternal")
  hints.enabled = True
  hints.is_enabled = True
  return hints


class TestCurveSpeedProfile(OpenpilotTestCase):
  def test_straight_route_has_no_curve_speed(self):
    s, v = build_curve_speed_profile(straight_route())
    assert len(s) > 0
    assert np.all(np.isinf(v))
    assert np.isinf(required_speed(s, v, 0.0))

  def test_curve_speed_matches_radius(self):
    route = curve_route(approach_m=0.0, radius=60.0)
    s, v = build_curve_speed_profile(route)
    finite = v[np.isfinite(v)]
    assert len(finite) > 0
    # sqrt(1.8 * 60) ~= 10.4 m/s; the sampled chord estimate should be close.
    assert 8.5 < float(np.median(finite)) < 12.0

  def test_signed_curvature_is_positive_right_negative_left(self):
    s, k = build_curvature_profile(curve_route(approach_m=0.0, radius=60.0))
    finite = k[np.abs(k) > 0.005]
    assert len(finite) > 0 and float(np.median(finite)) > 0.0  # curve_route is a right-hand arc
    # Mirror to the left and the sign flips.
    left = curve_route(approach_m=0.0, radius=60.0).copy()
    left[:, 0] *= -1.0
    _, kl = build_curvature_profile(left)
    finitel = kl[np.abs(kl) > 0.005]
    assert len(finitel) > 0 and float(np.median(finitel)) < 0.0

  def test_required_speed_accounts_for_braking_distance(self):
    s = np.array([0.0, 50.0, 100.0])
    v = np.array([30.0, 20.0, 10.0])
    # At 100 m from the 10 m/s point: sqrt(100 + 2 * 0.5 * 100) ~= 14.1
    assert abs(required_speed(s, v, 0.0) - np.sqrt(200.0)) < 1e-6
    # At 10 m away: sqrt(100 + 10) ~= 10.49
    assert abs(required_speed(s, v, 90.0) - np.sqrt(110.0)) < 1e-6


class TestNavRouteSpeedHints(OpenpilotTestCase):
  def setup_method(self):
    self.params = Params()
    self.params.put_bool(NAV_ROUTE_HINTS_PARAM, True, block=True)

  def test_curve_ahead_produces_speed_target(self):
    route = curve_route(approach_m=150.0, radius=60.0)
    hints = make_hints()
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)
    hints.update(sm, v_ego=25.0, a_ego=0.0, v_cruise=30.0, long_enabled=True, long_override=False, now=100.0)
    assert hints.is_active
    assert 10.0 < hints.output_v_target < 20.0
    assert hints.output_a_target == 0.0

  def test_disabled_and_override_states(self):
    route = curve_route(approach_m=0.0, radius=60.0)
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)

    hints = make_hints()
    hints.enabled = False
    hints.update(sm, 10.0, 0.0, 20.0, True, False, now=100.0)
    assert not hints.is_active and hints.output_v_target == V_CRUISE_UNSET

    hints = make_hints()
    hints.update(sm, 10.0, 0.0, 20.0, True, True, now=100.0)
    assert not hints.is_active and hints.output_v_target == V_CRUISE_UNSET

    hints = make_hints()
    hints.update(sm, 10.0, 0.0, 20.0, False, False, now=100.0)
    assert not hints.is_active and hints.output_v_target == V_CRUISE_UNSET

    hints = make_hints()
    sm.messages["gpsLocationExternal"].hasFix = False
    hints.update(sm, 10.0, 0.0, 20.0, True, False, now=100.0)
    assert not hints.is_active

  def test_no_target_when_cruise_is_already_below_curve_speed(self):
    hints = make_hints()
    sm = FakeSM(route=curve_route(approach_m=0.0, radius=60.0), gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)
    hints.update(sm, v_ego=8.0, a_ego=0.0, v_cruise=8.0, long_enabled=True, long_override=False, now=100.0)
    assert not hints.is_active

  def test_target_decreases_as_curve_gets_closer(self):
    route = curve_route(approach_m=150.0, radius=60.0)
    far = make_hints()
    far.update(FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True),
               10.0, 0.0, 30.0, True, False, now=100.0)
    near = make_hints()
    lat_near = 90.0 / METERS_PER_DEGREE
    near.update(FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=lat_near, longitude=0.0), updated_nav=True),
                10.0, 0.0, 30.0, True, False, now=100.0)
    assert far.is_active and near.is_active
    assert near.output_v_target < far.output_v_target

  def test_stale_gps_and_log_monotime_route_update(self):
    route = curve_route(approach_m=0.0, radius=60.0)
    hints = make_hints()
    stale_gps = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0),
                       updated_nav=True, recv_time={"gpsLocationExternal": 90.0})
    hints.update(stale_gps, 10.0, 0.0, 20.0, True, False, now=100.0)
    assert not hints.is_active

    hints = make_hints()
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=False)
    sm.logMonoTime = {"navRoute": 123}
    hints.update(sm, 10.0, 0.0, 20.0, True, False, now=100.0)
    assert hints.is_active and hints.output_v_target < 20.0

  def test_off_route_stale_and_cleared(self):
    route = curve_route(approach_m=0.0, radius=60.0)
    hints = make_hints()
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)
    hints.update(sm, 10.0, 0.0, 20.0, True, False, now=100.0)
    assert hints.is_active

    # GPS far to the side of the route.
    off_lon = (MAX_OFF_ROUTE + 20.0) / METERS_PER_DEGREE
    hints.update(FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=off_lon), updated_nav=False),
                 10.0, 0.0, 20.0, True, False, now=101.0)
    assert not hints.is_active

    # No navRoute resend within the timeout (GPS itself is still fresh).
    stale_now = 100.0 + ROUTE_TIMEOUT + 1.0
    hints.update(FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=False,
                        recv_time={"gpsLocationExternal": stale_now}),
                 10.0, 0.0, 20.0, True, False, now=stale_now)
    assert not hints.is_active

    # Destination cleared -> empty navRoute.
    hints = make_hints()
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)
    hints.update(sm, 10.0, 0.0, 20.0, True, False, now=100.0)
    sm = FakeSM(route=[], gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)
    hints.update(sm, 10.0, 0.0, 20.0, True, False, now=101.0)
    assert not hints.is_active and hints.output_v_target == V_CRUISE_UNSET

  def test_steering_hints_enabled_only_with_toggle(self):
    self.params.put_bool(NAV_STEERING_HINTS_PARAM, True, block=True)
    hints = NavRouteSteeringHints("gpsLocationExternal")
    hints.enabled = True
    route = curve_route(approach_m=0.0, radius=30.0)
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)
    hints.update(sm, v_ego=5.0, lat_active=True, now=100.0)
    assert hints.is_active
    assert 0.02 < hints.output_curvature < 0.05

    # Toggle off: no output even with a valid route.
    hints.enabled = False
    hints.update(sm, v_ego=5.0, lat_active=True, now=101.0)
    assert not hints.is_active and hints.output_curvature == 0.0

    # Lateral inactive: no output either.
    hints.enabled = True
    hints.update(sm, v_ego=5.0, lat_active=False, now=102.0)
    assert not hints.is_active and hints.output_curvature == 0.0

  def test_steering_hints_straight_and_off_route(self):
    self.params.put_bool(NAV_STEERING_HINTS_PARAM, True, block=True)
    hints = NavRouteSteeringHints("gpsLocationExternal")
    hints.enabled = True
    straight = FakeSM(route=straight_route(), gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True)
    hints.update(straight, v_ego=5.0, lat_active=True, now=100.0)
    assert not hints.is_active

    off_lon = (MAX_OFF_ROUTE + 20.0) / METERS_PER_DEGREE
    route = curve_route(approach_m=0.0, radius=30.0)
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=off_lon), updated_nav=True)
    hints.update(sm, v_ego=5.0, lat_active=True, now=101.0)
    assert not hints.is_active and hints.output_curvature == 0.0

  def test_update_targets_selects_nav_route(self):
    hints = make_hints()
    planner = SimpleNamespace(
      scc=SimpleNamespace(
        update=MagicMock(),
        vision=SimpleNamespace(output_v_target=V_CRUISE_UNSET, output_a_target=0.0),
        map=SimpleNamespace(output_v_target=V_CRUISE_UNSET, output_a_target=0.0),
      ),
      resolver=SimpleNamespace(update=MagicMock(), speed_limit=0.0, speed_limit_valid=False, speed_limit_last_valid=False,
                               speed_limit_final_last=0.0, distance=0.0, is_metric=True),
      sla=SimpleNamespace(update=MagicMock(), assist_selected=False, output_v_target=V_CRUISE_UNSET, output_a_target=0.0),
      slf=None,
      events_sp=SimpleNamespace(),
      nav_hints=hints,
      source=None,
      output_v_target=None,
      output_a_target=None,
      openpilot_longitudinal=True,
    )
    route = curve_route(approach_m=150.0, radius=60.0)
    sm = FakeSM(route=route, gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0), updated_nav=True,
                recv_time={"gpsLocationExternal": time.monotonic()})
    v_target, a_target = LongitudinalPlannerSP.update_targets(planner, sm, v_ego=20.0, a_ego=0.0, v_cruise=30.0)
    assert planner.source == LongitudinalPlanSource.navRoute
    assert 10.0 < v_target < 25.0
    assert a_target == 0.0

    # A straight route (or disabled hints) leaves the cruise source in charge.
    straight_sm = FakeSM(route=straight_route(), gps=SimpleNamespace(hasFix=True, latitude=0.0, longitude=0.0),
                         updated_nav=True, recv_time={"gpsLocationExternal": time.monotonic()})
    hints.reset()
    v_target, _ = LongitudinalPlannerSP.update_targets(planner, straight_sm, v_ego=20.0, a_ego=0.0, v_cruise=30.0)
    assert planner.source == LongitudinalPlanSource.cruise
    assert v_target == 30.0
