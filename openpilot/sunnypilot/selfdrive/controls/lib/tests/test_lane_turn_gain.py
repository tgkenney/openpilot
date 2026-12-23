import itertools
import unittest

import numpy as np

from openpilot.cereal import log
from openpilot.sunnypilot.selfdrive.controls.lib.lane_turn_gain import (
  LaneTurnGain, TurnDirection, TURN_PLAN_LEAD, TURN_PLAN_MAX_CURVATURE, TURN_PLAN_SPEED_BP, plan_curvature,
  TURN_RIGHT_MAX_RATIO, TURN_RIGHT_MIN_CAP, TURN_EXIT_RATE,
)

LEFT, RIGHT, NONE = TurnDirection.turnLeft, TurnDirection.turnRight, TurnDirection.none
FULL_BLEND_FRAMES = 60  # > 0.5 s at 100 Hz


def settle(g, k, v, direction, active=True, frames=FULL_BLEND_FRAMES, plan_k=None, route_k=None):
  out = None
  for _ in range(frames):
    out = g.update(k, v, direction, active, plan_k, route_k=route_k)
  return out


class TestLaneTurnPlanFollow(unittest.TestCase):
  def test_plan_curvature_from_model_plan(self):
    t = np.linspace(0, 10, 1001)  # 10 ms steps
    vel = np.full(1001, 4.0)
    yaw = np.where(t < TURN_PLAN_LEAD - 0.1, 0.1, 0.4)  # yaw rate rising before the lead point
    self.assertAlmostEqual(plan_curvature(t, yaw, vel), 0.4 / 4.0, places=6)
    self.assertAlmostEqual(plan_curvature(t, yaw, vel, lead=0.05), 0.1 / 4.0, places=6)  # read nearer: not yet turning
    self.assertAlmostEqual(plan_curvature(t, yaw, np.full(1001, 0.2)), 0.4, places=6)  # speed floored at 1 m/s
    self.assertIsNone(plan_curvature([], [], []))
    self.assertIsNone(plan_curvature(t, yaw[:5], vel))

  def test_follows_plan_into_the_turn(self):
    # route 0000009e seg 16 before the driver steered: action 0.019, plan ahead 0.076
    self.assertAlmostEqual(settle(LaneTurnGain(), 0.019, 4.0, RIGHT, plan_k=0.076), 0.076, places=6)
    self.assertAlmostEqual(settle(LaneTurnGain(), -0.025, 3.5, LEFT, plan_k=-0.072), -0.072, places=6)

  def test_no_plan_no_change(self):
    # nothing beyond the model's action without a plan: no fixed gain any more
    self.assertEqual(settle(LaneTurnGain(), 0.08, 3.0, RIGHT), 0.08)
    self.assertEqual(settle(LaneTurnGain(), -0.08, 3.0, LEFT), -0.08)

  def test_plan_never_loosens(self):
    # the plan bending less than the action: keep the action
    self.assertEqual(settle(LaneTurnGain(), 0.09, 4.0, RIGHT, plan_k=0.05), 0.09)
    # plan bending the other way
    self.assertEqual(settle(LaneTurnGain(), 0.03, 4.0, RIGHT, plan_k=-0.08), 0.03)

  def test_plan_ignored_for_lane_keeping(self):
    self.assertEqual(settle(LaneTurnGain(), 0.004, 4.0, RIGHT, plan_k=0.015), 0.004)

  def test_plan_needs_turn_desire(self):
    self.assertEqual(settle(LaneTurnGain(), 0.02, 4.0, NONE, plan_k=0.1), 0.02)
    self.assertEqual(settle(LaneTurnGain(), 0.02, 4.0, None, plan_k=0.1), 0.02)  # modelDataV2SP not alive
    self.assertEqual(settle(LaneTurnGain(), 0.02, 4.0, RIGHT, active=False, plan_k=0.1), 0.02)

  def test_plan_capped(self):
    # left: right turns have their own, tighter cap (test_right_turn_capped_relative_to_action)
    self.assertAlmostEqual(settle(LaneTurnGain(), -0.05, 3.0, LEFT, plan_k=-0.3), -TURN_PLAN_MAX_CURVATURE, places=6)
    # the action alone past the cap is left alone
    self.assertEqual(settle(LaneTurnGain(), 0.19, 3.0, RIGHT, plan_k=0.3), 0.19)
    self.assertEqual(settle(LaneTurnGain(), -0.19, 3.0, LEFT, plan_k=-0.3), -0.19)

  def test_plan_speed_window(self):
    full = -settle(LaneTurnGain(), -0.02, TURN_PLAN_SPEED_BP[0], LEFT, plan_k=-0.1)
    mid = -settle(LaneTurnGain(), -0.02, sum(TURN_PLAN_SPEED_BP) / 2, LEFT, plan_k=-0.1)
    off = -settle(LaneTurnGain(), -0.02, TURN_PLAN_SPEED_BP[1] + 0.5, LEFT, plan_k=-0.1)
    self.assertAlmostEqual(full, 0.1, places=6)  # full strength up to ~12 mph
    self.assertLess(mid, full)
    self.assertGreater(mid, 0.02)
    self.assertEqual(off, 0.02)

  def test_plan_blends_in_and_out(self):
    g = LaneTurnGain()
    outs = [g.update(0.02, 4.0, RIGHT, True, 0.1) for _ in range(FULL_BLEND_FRAMES)]
    steps = [abs(b - a) for a, b in itertools.pairwise(outs)]
    self.assertLess(max(steps), 0.002)  # no step in the command
    first_off = g.update(0.02, 4.0, NONE, True, 0.1)
    self.assertLess(abs(first_off - outs[-1]), 0.002)  # no jump when the turn desire ends
    self.assertEqual(settle(g, 0.02, 4.0, NONE, plan_k=0.1), 0.02)

  def test_enum_read_from_message(self):
    # controlsd gets the direction from a capnp reader, not a plain int: a dict lookup on it missed once
    for name, k, p in (('turnLeft', -0.03, -0.08), ('turnRight', 0.03, 0.08)):
      msg = log.Event.new_message()
      msg.init('modelDataV2SP')
      msg.modelDataV2SP.laneTurnDirection = name
      with log.Event.from_bytes(msg.to_bytes()) as ev:
        direction = ev.modelDataV2SP.laneTurnDirection
        out = settle(LaneTurnGain(), k, 3.0, direction, plan_k=p)
      self.assertAlmostEqual(out, p, places=6, msg=name)

  def test_route_curvature_follows_when_plan_is_missing_or_low(self):
    self.assertAlmostEqual(settle(LaneTurnGain(), -0.025, 3.5, LEFT, plan_k=None, route_k=-0.072), -0.072, places=6)
    self.assertAlmostEqual(settle(LaneTurnGain(), -0.025, 3.5, LEFT, plan_k=-0.03, route_k=-0.08), -0.08, places=6)
    self.assertAlmostEqual(settle(LaneTurnGain(), 0.019, 3.5, RIGHT, plan_k=None, route_k=0.14), TURN_RIGHT_MIN_CAP, places=4)

  def test_route_curvature_caps_and_never_loosens(self):
    self.assertAlmostEqual(settle(LaneTurnGain(), -0.05, 3.0, LEFT, route_k=-0.3), -TURN_PLAN_MAX_CURVATURE, places=6)
    self.assertEqual(settle(LaneTurnGain(), 0.09, 4.0, RIGHT, route_k=0.05), 0.09)
    self.assertEqual(settle(LaneTurnGain(), 0.03, 4.0, RIGHT, route_k=-0.08), 0.03)
    self.assertEqual(settle(LaneTurnGain(), -0.02, 4.0, LEFT, route_k=0.08), -0.02)

  def test_route_curvature_off_or_dropped_has_no_effect(self):
    g = LaneTurnGain()
    self.assertEqual(settle(g, 0.02, 3.0, RIGHT, plan_k=0.076), settle(g, 0.02, 3.0, RIGHT, plan_k=0.076, route_k=None))
    # A route hint that disappears stops contributing.
    g = LaneTurnGain()
    self.assertAlmostEqual(settle(g, -0.025, 3.5, LEFT, plan_k=None, route_k=-0.07), -0.07, places=6)
    self.assertEqual(settle(g, -0.025, 3.5, LEFT, plan_k=None, route_k=None), -0.025)

  def test_route_curvature_respects_speed_window(self):
    off = settle(LaneTurnGain(), -0.02, TURN_PLAN_SPEED_BP[1] + 0.5, LEFT, route_k=-0.1)
    self.assertAlmostEqual(off, -0.02, places=6)

  def test_plan_lead_reasonable(self):
    self.assertTrue(0.3 <= TURN_PLAN_LEAD <= 1.0)

  def test_plan_noise_smoothed(self):
    # route 000000b3: the plan jumps frame to frame; the command must not follow every jump
    rng = np.random.default_rng(0)
    g = LaneTurnGain()
    outs = [g.update(-0.05, 3.0, LEFT, True, -0.10 + rng.normal(0, 0.01)) for _ in range(500)]
    tail = np.array(outs[200:])
    self.assertAlmostEqual(float(tail.mean()), -0.10, delta=0.005)
    self.assertLess(float(np.std(np.diff(tail))), 0.002)

  def test_right_turn_capped_relative_to_action(self):
    # route 000000b3 468 s: action 0.071, plan ~0.14 -> clipped the curb; capped at 1.3x
    out = settle(LaneTurnGain(), 0.071, 3.5, RIGHT, frames=300, plan_k=0.14)
    self.assertAlmostEqual(out, TURN_RIGHT_MAX_RATIO * 0.071, places=4)
    # a lagging action can still turn in up to the floor
    out = settle(LaneTurnGain(), 0.019, 3.5, RIGHT, frames=300, plan_k=0.14)
    self.assertAlmostEqual(out, TURN_RIGHT_MIN_CAP, places=4)
    # left turns keep the full plan
    out = settle(LaneTurnGain(), -0.071, 3.5, LEFT, frames=300, plan_k=-0.14)
    self.assertAlmostEqual(out, -0.14, places=4)


  def test_exit_follows_action_unwind(self):
    # route 000000b4: action unwinds 0.10 -> 0 after the turn while the smoothed plan stays at ~0.13;
    # the command must come back with the action, not hold at TURN_RIGHT_MIN_CAP
    for direction, k in ((RIGHT, 1.0), (LEFT, -1.0)):
      g = LaneTurnGain()
      for _ in range(200):
        g.update(k * 0.10, 3.5, direction, True, k * 0.13)
      outs = []
      for i in range(200):
        a = k * max(0.10 - 0.0006 * i, 0.0)
        outs.append(g.update(a, 3.5, direction, True, k * 0.13))
      # well into the unwind (action 0.04) the command is the action
      self.assertAlmostEqual(outs[100], k * 0.04, places=4)
      self.assertAlmostEqual(outs[-1], 0.0, places=4)

  def test_exit_does_not_touch_turn_in(self):
    # the action rising with the plan ahead of it is still followed
    g = LaneTurnGain()
    out = 0.0
    for i in range(150):
      out = g.update(0.02 + 0.0004 * i, 3.5, RIGHT, True, 0.12)
    self.assertGreater(out, 0.02 + 0.0004 * 149 + 0.005)
    self.assertEqual(g.exit, 0.0)
    self.assertGreater(TURN_EXIT_RATE, 0.0)


if __name__ == "__main__":
  unittest.main()
