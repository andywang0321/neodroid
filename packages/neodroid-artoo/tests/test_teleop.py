"""The DROID-style Cartesian teleop QP and its action helpers (design 02/04).

Pure: synthetic/analytic Jacobians, no hardware; tracking, box, nullspace, KKT, values.
"""

from __future__ import annotations

import unittest

import numpy as np
from artoo import droid, teleop

#: A valid DROID pose (joint 4 is always negative; the zero vector is out of limits).
POSE = np.array([0.4, 1.0, 0.0, -1.6, 0.0, 1.5, 0.0])
SCALE = droid.ACTION_SCALE
MARGIN = droid.JOINT_LIMIT_MARGIN_RAD
REG = droid.REGULARIZATION_WEIGHT
GAIN = droid.NULLSPACE_GAIN


def planar_jacobian(q: np.ndarray) -> np.ndarray:
    """6x7 zero Jacobian of a 2-link planar arm in x-y (l1 = l2 = 1) plus yaw."""
    jacobian = np.zeros((6, 7))
    s1, c1 = np.sin(q[0]), np.cos(q[0])
    s12, c12 = np.sin(q[0] + q[1]), np.cos(q[0] + q[1])
    jacobian[0, 0], jacobian[0, 1] = -s1 - s12, -s12
    jacobian[1, 0], jacobian[1, 1] = c1 + c12, c12
    jacobian[5, 6] = 1.0
    return jacobian


def planar_tip(q: np.ndarray) -> np.ndarray:
    """(x, y) of the 2-link arm tip for :func:`planar_jacobian`."""
    return np.array([np.cos(q[0]) + np.cos(q[0] + q[1]), np.sin(q[0]) + np.sin(q[0] + q[1])])


def box(q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    bounds = teleop.joint_delta_bounds(q)
    assert bounds is not None
    return bounds


def _assert_box_kkt(
    case: unittest.TestCase, q: np.ndarray, jacobian: np.ndarray, delta: np.ndarray, result: teleop.IkResult
) -> None:
    """The result is the exact optimum: feasible and satisfying the box KKT conditions."""
    case.assertTrue(result.ok, result.failure)
    assert result.dq is not None
    dq = result.dq
    lower, upper = box(q)
    case.assertTrue(np.all(dq >= lower - 1e-9) and np.all(dq <= upper + 1e-9), (dq, lower, upper))
    case.assertTrue(np.all(np.abs(dq) <= SCALE + 1e-12))
    projector = np.eye(droid.DOF) - np.linalg.pinv(jacobian) @ jacobian
    hessian = jacobian.T @ jacobian + REG * np.eye(droid.DOF) + GAIN * projector
    reference = GAIN * (teleop.NULLSPACE_REFERENCE - q)
    gradient = hessian @ dq - (jacobian.T @ delta + GAIN * (projector @ reference))
    free = (dq > lower + 1e-8) & (dq < upper - 1e-8)
    case.assertLess(float(np.max(np.abs(gradient[free]), initial=0.0)), 1e-7)
    case.assertTrue(np.all(gradient[dq <= lower + 1e-8] > -1e-7), gradient)
    case.assertTrue(np.all(gradient[dq >= upper - 1e-8] < 1e-7), gradient)


class TestPlanarTracking(unittest.TestCase):
    def test_a_reachable_planar_delta_is_tracked(self) -> None:
        q = POSE.copy()
        jacobian = planar_jacobian(q)
        dq_true = np.array([0.05, -0.04, 0.0, 0.0, 0.0, 0.0, 0.0])
        delta = jacobian @ dq_true
        result = teleop.solve_cartesian_delta(q, jacobian, delta)
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        lower, upper = box(q)
        self.assertTrue(np.all(result.dq >= lower - 1e-9) and np.all(result.dq <= upper + 1e-9))
        self.assertTrue(np.all(np.abs(result.dq) <= SCALE + 1e-12))
        residual = np.linalg.norm(jacobian @ result.dq - delta)
        self.assertLess(residual, 0.05 * np.linalg.norm(delta))
        moved = planar_tip(q + result.dq) - planar_tip(q)
        self.assertGreater(float(np.dot(moved, delta[:2])), 0.0)
        _assert_box_kkt(self, q, jacobian, delta, result)

    def test_an_unreachable_delta_returns_the_constrained_best_fit(self) -> None:
        q = POSE.copy()
        jacobian = planar_jacobian(q)
        delta = np.array([0.075, 0.0, 0.0, 0.0, 0.0, 0.0])  # x only; the arm is not at the x axis
        result = teleop.solve_cartesian_delta(q, jacobian, delta)
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        self.assertTrue(np.all(np.abs(result.dq) <= SCALE + 1e-12))
        _assert_box_kkt(self, q, jacobian, delta, result)

    def test_the_joint_scale_and_limit_margin_bound_the_solution(self) -> None:
        q = POSE.copy()
        q[3] = -2.7  # room toward the lower (DROID) limit: about -0.0718 rad
        jacobian = np.zeros((6, 7))
        jacobian[:6, :6] = np.eye(6)
        delta = np.array([0.0, 0.0, 0.0, -0.2, 0.0, 0.0])
        result = teleop.solve_cartesian_delta(q, jacobian, delta)
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        lower, upper = box(q)
        self.assertAlmostEqual(float(lower[3]), -0.0718, places=4)
        self.assertAlmostEqual(float(result.dq[3]), float(lower[3]), places=9)
        self.assertGreaterEqual(float(q[3] + result.dq[3]), float(droid.JOINT_LIMITS[3, 0] + MARGIN) - 1e-12)
        self.assertTrue(np.all(np.abs(result.dq) <= SCALE + 1e-12))
        self.assertAlmostEqual(float(result.dq[0]), 0.0, places=9)  # other joints do not move
        _assert_box_kkt(self, q, jacobian, delta, result)

    def test_a_delta_beyond_the_scale_is_clipped_at_the_box(self) -> None:
        q = POSE.copy()
        jacobian = np.zeros((6, 7))
        jacobian[:6, :6] = 0.2 * np.eye(6)  # a weak Jacobian wants |dq| far above 0.2
        delta = np.full(6, 0.075)
        result = teleop.solve_cartesian_delta(q, jacobian, delta)
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        np.testing.assert_allclose(result.dq[:6], SCALE, atol=1e-9)
        _assert_box_kkt(self, q, jacobian, delta, result)


class TestLimits(unittest.TestCase):
    def test_joint_delta_bounds_clamp_to_the_scale_and_the_margin(self) -> None:
        q = droid.RESET_JOINTS.copy()
        lower, upper = box(q)
        self.assertTrue(np.all(lower >= -SCALE) and np.all(upper <= SCALE))
        self.assertTrue(np.all(q + lower >= droid.JOINT_LIMITS[:, 0] + MARGIN - 1e-12))
        self.assertTrue(np.all(q + upper <= droid.JOINT_LIMITS[:, 1] - MARGIN + 1e-12))
        self.assertTrue(np.any(lower == -SCALE) and np.any(upper == SCALE))

    def test_at_exactly_the_margin_boundary_the_box_is_still_feasible(self) -> None:
        q = droid.JOINT_LIMITS[:, 0] + MARGIN
        lower, upper = box(q)
        np.testing.assert_allclose(lower, 0.0)
        self.assertTrue(np.all(upper > 0.0))
        result = teleop.solve_cartesian_delta(q, np.eye(6, 7), -np.ones(6) * 0.05)
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        self.assertTrue(np.all(result.dq >= -1e-9))

    def test_outside_the_limits_or_inside_the_margin_is_no_feasible_delta(self) -> None:
        jacobian = np.zeros((6, 7))
        for q in (
            droid.JOINT_LIMITS[:, 0] - 0.01,
            droid.JOINT_LIMITS[:, 1] + 0.01,
            droid.JOINT_LIMITS[:, 1] - 0.05,
        ):
            result = teleop.solve_cartesian_delta(q, jacobian, np.zeros(6))
            self.assertFalse(result.ok)
            self.assertIsNone(result.dq)
            self.assertEqual(result.failure, teleop.FAILURE_NO_FEASIBLE_DELTA)
        self.assertIsNone(teleop.joint_delta_bounds(np.zeros(6)))
        self.assertIsNone(teleop.joint_delta_bounds(np.full(7, np.nan)))


class TestNullspaceBias(unittest.TestCase):
    def test_nullspace_moves_toward_zero_without_moving_the_flange(self) -> None:
        jacobian = np.zeros((6, 7))
        jacobian[:6, :6] = np.eye(6)  # nullspace = span(e7)
        q = droid.RESET_JOINTS.copy()
        q[0] = 1.0  # in the row space: must NOT be pulled toward zero
        q[6] = 1.0  # the one nullspace coordinate: must be pulled toward zero
        result = teleop.solve_cartesian_delta(q, jacobian, np.zeros(6))
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        np.testing.assert_allclose(jacobian @ result.dq, 0.0, atol=1e-9)
        np.testing.assert_allclose(result.dq[:6], 0.0, atol=1e-9)
        self.assertLess(float(result.dq[6]), 0.0)
        expected = -(GAIN / (REG + GAIN)) * GAIN * q[6]
        self.assertAlmostEqual(float(result.dq[6]), expected, places=9)

    def test_the_pull_grows_with_the_distance_from_the_reference(self) -> None:
        jacobian = np.zeros((6, 7))
        jacobian[:6, :6] = np.eye(6)
        pulls = []
        for distance in (0.5, 1.5, 2.0):
            q = droid.RESET_JOINTS.copy()
            q[6] = distance
            result = teleop.solve_cartesian_delta(q, jacobian, np.zeros(6))
            assert result.dq is not None
            pulls.append(-float(result.dq[6]))
        self.assertTrue(pulls[0] < pulls[1] < pulls[2])

    def test_at_the_reference_pose_the_nullspace_bias_vanishes(self) -> None:
        jacobian = np.zeros((6, 7))
        jacobian[:6, :6] = np.eye(6)
        result = teleop.solve_cartesian_delta(droid.RESET_JOINTS, jacobian, np.zeros(6))
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        np.testing.assert_allclose(result.dq, 0.0, atol=1e-12)

    def test_a_full_rank_jacobian_leaves_only_one_nullspace_direction(self) -> None:
        rng = np.random.default_rng(7)
        q = POSE.copy()
        jacobian = rng.normal(size=(6, 7))
        result = teleop.solve_cartesian_delta(q, jacobian, np.zeros(6))
        self.assertTrue(result.ok, result.failure)
        assert result.dq is not None
        self.assertLess(float(np.linalg.norm(jacobian @ result.dq)), 1e-9)
        self.assertGreater(float(np.linalg.norm(result.dq)), 1e-4)


class TestOptimality(unittest.TestCase):
    def test_random_problems_satisfy_the_box_kkt_conditions(self) -> None:
        rng = np.random.default_rng(20261216)
        for _ in range(25):
            q = rng.uniform(droid.JOINT_LIMITS[:, 0] + MARGIN, droid.JOINT_LIMITS[:, 1] - MARGIN)
            jacobian = rng.normal(size=(6, 7))
            delta = rng.normal(size=6) * 0.05
            result = teleop.solve_cartesian_delta(q, jacobian, delta)
            _assert_box_kkt(self, q, jacobian, delta, result)

    def test_the_same_inputs_give_the_same_solution(self) -> None:
        q = POSE.copy()
        jacobian = planar_jacobian(q)
        delta = jacobian @ np.array([0.05, -0.04, 0.0, 0.0, 0.0, 0.0, 0.0])
        first = teleop.solve_cartesian_delta(q, jacobian, delta)
        second = teleop.solve_cartesian_delta(q, jacobian, delta)
        assert first.dq is not None and second.dq is not None
        np.testing.assert_array_equal(first.dq, second.dq)

    def test_singular_and_zero_jacobians_stay_finite(self) -> None:
        rng = np.random.default_rng(11)
        zero = np.zeros((6, 7))
        rank_one = np.outer(np.ones(6), np.arange(1.0, 8.0))
        duplicated = np.vstack([zero[:3], zero[:3]])
        for jacobian in (zero, rank_one, duplicated):
            delta = rng.normal(size=6) * 0.05
            result = teleop.solve_cartesian_delta(POSE, jacobian, delta)
            self.assertTrue(result.ok, result.failure)
            assert result.dq is not None
            self.assertTrue(np.all(np.isfinite(result.dq)))
            self.assertTrue(np.all(np.abs(result.dq) <= SCALE + 1e-12))
            _assert_box_kkt(self, POSE, jacobian, delta, result)


class TestFailureValues(unittest.TestCase):
    def test_malformed_inputs_are_invalid_input_values(self) -> None:
        q, jacobian, delta = POSE, planar_jacobian(POSE), np.zeros(6)
        cases = [
            (q[:-1], jacobian, delta),
            (q, jacobian[:5], delta),
            (q, jacobian, delta[:-1]),
            (np.full(7, np.nan), jacobian, delta),
            (q, np.full((6, 7), np.inf), delta),
            (q, jacobian, np.array([np.nan, 0.0, 0.0, 0.0, 0.0, 0.0])),
            (np.zeros((7, 1)), jacobian, delta),
            ("q", jacobian, delta),
            (q, jacobian, None),
        ]
        for bad_q, bad_jacobian, bad_delta in cases:
            result = teleop.solve_cartesian_delta(bad_q, bad_jacobian, bad_delta)
            self.assertFalse(result.ok)
            self.assertIsNone(result.dq)
            self.assertEqual(result.failure, teleop.FAILURE_INVALID_INPUT)

    def test_ok_flag_follows_the_delta(self) -> None:
        self.assertFalse(teleop.IkResult().ok)
        self.assertFalse(teleop.IkResult(dq=None, failure="x").ok)
        self.assertTrue(teleop.IkResult(dq=np.zeros(7)).ok)


class TestDroidCartesianHelpers(unittest.TestCase):
    def test_parse_cartesian_action_accepts_seven_finite_numbers(self) -> None:
        values, problem = droid.parse_cartesian_action([0.5, 0, 0, 0, 0, 1, 0.25])
        self.assertIsNone(problem)
        self.assertEqual(values, (0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.25))
        self.assertEqual(droid.parse_cartesian_action(None), (None, None))
        cases = [
            ([0.0] * 6, "7 values"),
            ([0.0] * 8, "7 values"),
            ([0.0] * 6 + [float("nan")], "finite"),
            ([0.0] * 6 + [float("inf")], "finite"),
            ([0.0] * 6 + [True], "numbers"),
            ("not-a-list", "list"),
            ({"a": 1}, "list"),
        ]
        for action, text in cases:
            values, problem = droid.parse_cartesian_action(action)
            self.assertIsNone(values)
            self.assertIsNotNone(problem)
            self.assertIn(text, problem or "")

    def test_l2_normalization_scales_each_triple_only_above_unit_norm(self) -> None:
        unchanged = np.array([0.3, 0.4, 0.0, 0.5, 0.0, 0.0])
        np.testing.assert_allclose(droid.normalize_cartesian_velocity(unchanged), unchanged)
        normalized = droid.normalize_cartesian_velocity(np.array([3.0, 4.0, 0.0, 0.0, 2.0, 0.0]))
        np.testing.assert_allclose(normalized, [0.6, 0.8, 0.0, 0.0, 1.0, 0.0])
        self.assertAlmostEqual(float(np.linalg.norm(normalized[:3])), 1.0)
        self.assertAlmostEqual(float(np.linalg.norm(normalized[3:])), 1.0)
        only_linear = droid.normalize_cartesian_velocity(np.array([3.0, 4.0, 0.0, 0.2, 0.0, 0.0]))
        np.testing.assert_allclose(only_linear[3:], [0.2, 0.0, 0.0])

    def test_cartesian_delta_scales_linear_by_0_075_and_angular_by_0_15(self) -> None:
        np.testing.assert_allclose(droid.cartesian_delta((1, 0, 0, 0, 0, 0, 0)), [0.075, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(droid.cartesian_delta([0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]), [0, 0, 0, 0, 0.15, 0])
        np.testing.assert_allclose(droid.cartesian_delta([3, 4, 0, 0, 2, 0, 0.7]), [0.045, 0.06, 0.0, 0.0, 0.15, 0.0])
        np.testing.assert_allclose(droid.cartesian_delta([0.0] * 7), np.zeros(6))


if __name__ == "__main__":
    unittest.main()
