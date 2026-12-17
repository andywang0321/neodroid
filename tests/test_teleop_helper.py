"""Tests for the SpaceMouse teleop helper: examples/teleop.py + examples/teleop_core.py.

The module is loaded by file path (examples/ is not a package); no SpaceMouse,
Terminal or station is touched: the device, robot and keyboard are fakes.
"""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from tests.teleop_support import FakeClock, FakeRobot, load_teleop

teleop = load_teleop()
core = teleop.core


class TestAxisMapping(unittest.TestCase):
    def test_axes_map_in_action_order(self) -> None:
        state = core.DeviceState(x=0.5, y=-0.4, z=0.3, roll=0.2, pitch=-0.1, yaw=0.6)
        self.assertEqual(core.map_axes(state, 0.0), [0.5, -0.4, 0.3, 0.2, -0.1, 0.6])

    def test_deadband_zeroes_values_up_to_the_boundary(self) -> None:
        state = core.DeviceState(x=0.05, y=0.051, z=-0.049, roll=1.0, pitch=-1.0, yaw=0.0)
        self.assertEqual(core.map_axes(state, 0.05), [0.0, 0.051, 0.0, 1.0, -1.0, 0.0])

    def test_values_are_clamped_and_non_finite_axes_are_zero(self) -> None:
        state = core.DeviceState(x=2.0, y=-3.0, z=0.0, roll=0.0, pitch=0.0, yaw=float("nan"))
        self.assertEqual(core.map_axes(state, 0.05), [1.0, -1.0, 0.0, 0.0, 0.0, 0.0])

    def test_invert_flips_only_the_named_axes(self) -> None:
        state = core.DeviceState(x=0.5, y=0.5, z=0.5, roll=0.5, pitch=0.5, yaw=0.5)
        self.assertEqual(core.map_axes(state, 0.0, frozenset({"x", "rz"})), [-0.5, 0.5, 0.5, 0.5, 0.5, -0.5])

    def test_invert_spec_parses_to_axis_names(self) -> None:
        self.assertEqual(core.parse_invert(" x, rz "), frozenset({"x", "rz"}))
        self.assertEqual(core.parse_invert(""), frozenset())
        with self.assertRaises(ValueError):
            core.parse_invert("x,up")

    def test_snapshot_freezes_a_pyspacemouse_like_state(self) -> None:
        raw = SimpleNamespace(x=0.5, y=-0.25, buttons=[1, 0, 0])
        state = core.snapshot(raw)
        self.assertEqual((state.x, state.y, state.buttons), (0.5, -0.25, (1, 0, 0)))


class TestGripperToggle(unittest.TestCase):
    def test_press_edge_toggles_and_holding_does_not(self) -> None:
        latch = core.GripperToggle()
        self.assertEqual(latch.value(), 0.0)
        self.assertTrue(latch.update([1, 0]))
        self.assertEqual(latch.value(), 1.0)
        self.assertFalse(latch.update([1, 0]))
        self.assertFalse(latch.update([0, 0]))
        self.assertEqual(latch.value(), 1.0)
        self.assertTrue(latch.update([0, 1]))
        self.assertEqual(latch.value(), 0.0)

    def test_both_buttons_together_toggle_only_once(self) -> None:
        latch = core.GripperToggle()
        self.assertTrue(latch.update([1, 1]))
        self.assertFalse(latch.update([1, 1]))
        self.assertEqual(latch.value(), 1.0)

    def test_a_first_reading_with_a_button_down_counts_as_a_press(self) -> None:
        latch = core.GripperToggle()
        self.assertTrue(latch.update([1]))
        self.assertEqual(latch.value(), 1.0)

    def test_disabled_never_toggles(self) -> None:
        latch = core.GripperToggle(enabled=False)
        self.assertFalse(latch.update([1, 0]))
        self.assertEqual(latch.value(), 0.0)


class TestKeyboardStateMachine(unittest.TestCase):
    def setUp(self) -> None:
        self.robot = FakeRobot()
        self.lines: list[str] = []
        self.operator = core.Operator(
            self.robot,
            core.Options(dataset="pick-block", task="pick up the block", format="v3.0"),
            say=self.lines.append,
        )

    def test_space_resets_then_starts_an_episode(self) -> None:
        self.assertFalse(self.operator.on_key(" "))
        self.assertEqual(self.robot.calls, [("reset",), ("start_recording", "pick-block", "pick up the block", "v3.0")])
        self.assertIsNotNone(self.operator.handle)
        self.assertEqual(self.operator.handle.episode_index, 0)
        self.assertIn("[episode 0] started (dataset pick-block, v3.0)", self.lines)

    def test_no_step_is_sent_before_the_first_reset(self) -> None:
        self.operator.step_once(core.DeviceState(x=0.5))
        self.assertEqual(self.robot.steps, [])
        self.operator.on_key(" ")
        self.operator.step_once(core.DeviceState(x=0.5))
        self.assertEqual(len(self.robot.steps), 1)

    def test_s_commits_success_and_f_commits_failure(self) -> None:
        self.operator.on_key(" ")
        first = self.operator.handle
        self.operator.on_key("s")
        self.assertEqual(first.outcomes, [True])
        self.assertIsNone(self.operator.handle)
        self.assertIn("[episode 0] stopped success, 3 frames", self.lines)
        self.operator.on_key(" ")
        second = self.operator.handle
        self.operator.on_key("f")
        self.assertEqual(second.outcomes, [False])
        self.assertIn("[episode 1] stopped failure, 3 frames", self.lines)

    def test_redo_discards_resets_and_starts_a_new_episode(self) -> None:
        self.operator.on_key(" ")
        first = self.operator.handle
        self.robot.calls.clear()
        self.operator.on_key("r")
        self.assertEqual(self.robot.calls, [("reset",), ("start_recording", "pick-block", "pick up the block", "v3.0")])
        self.assertIsNot(self.operator.handle, first)
        self.assertFalse(first.active)
        self.assertEqual(self.operator.handle.episode_index, 1)
        self.assertIn("[episode 0] discarded (redo)", self.lines)
        self.assertIn("[episode 1] started (dataset pick-block, v3.0)", self.lines)

    def test_q_discards_the_in_progress_episode(self) -> None:
        self.operator.on_key(" ")
        first = self.operator.handle
        self.assertTrue(self.operator.on_key("q"))
        self.assertIsNone(self.operator.handle)
        self.assertFalse(first.active)
        self.assertEqual(first.outcomes, [])
        self.assertIn("[episode 0] discarded (quit)", self.lines)

    def test_space_while_recording_does_not_restart(self) -> None:
        self.operator.on_key(" ")
        first = self.operator.handle
        self.robot.calls.clear()
        self.operator.on_key(" ")
        self.assertIs(self.operator.handle, first)
        self.assertEqual(self.robot.calls, [])
        self.assertTrue(any("already in progress" in line for line in self.lines))

    def test_teleop_only_space_resets_and_sfr_are_noops(self) -> None:
        robot = FakeRobot()
        lines: list[str] = []
        operator = core.Operator(robot, core.Options(), say=lines.append)
        operator.on_key(" ")
        self.assertEqual(robot.calls, [("reset",)])
        self.assertIsNone(operator.handle)
        for key in "sfr":
            operator.on_key(key)
        self.assertEqual(robot.calls, [("reset",)])
        self.assertEqual(sum("no --dataset given" in line for line in lines), 3)
        self.assertTrue(operator.on_key("q"))

    def test_stop_without_an_episode_is_a_note(self) -> None:
        self.operator.on_key("s")
        self.assertEqual(self.robot.calls, [])
        self.assertTrue(any("no episode is being recorded" in line for line in self.lines))

    def test_recording_error_on_start_is_reported_and_keeps_the_session(self) -> None:
        self.robot.fail_start = "format_mismatch"
        self.operator.on_key(" ")
        self.assertIsNone(self.operator.handle)
        self.assertTrue(any("could not start recording: format_mismatch" in line for line in self.lines))
        self.assertTrue(self.operator.on_key("q"))

    def test_station_aborted_recording_is_forgotten(self) -> None:
        self.operator.on_key(" ")
        self.robot.force_inactive = True
        self.operator.check_recording()
        self.assertIsNone(self.operator.handle)
        self.assertTrue(any("no longer active" in line for line in self.lines))
        self.lines.clear()
        self.operator.on_key("s")
        self.assertTrue(any("no episode is being recorded" in line for line in self.lines))

    def test_recording_aborted_warning_checks_the_spec(self) -> None:
        self.operator.on_key(" ")
        self.robot.force_inactive = True
        self.robot.push_warning("recording_aborted")
        self.operator.report_warnings()
        self.assertIsNone(self.operator.handle)
        self.assertIn("[warning] recording_aborted", self.lines)

    def test_periodic_spec_check_notices_an_aborted_recording(self) -> None:
        robot = FakeRobot()
        lines: list[str] = []
        operator = core.Operator(robot, core.Options(dataset="d", task="t"), say=lines.append, spec_every_ticks=2)
        operator.on_key(" ")
        robot.force_inactive = True
        operator.step_once(core.DeviceState())
        self.assertIsNotNone(operator.handle)
        operator.step_once(core.DeviceState())
        self.assertIsNone(operator.handle)
        self.assertTrue(any("no longer active" in line for line in lines))

    def test_warnings_print_once_while_they_persist(self) -> None:
        robot = FakeRobot()
        lines: list[str] = []
        operator = core.Operator(robot, core.Options(), say=lines.append)
        robot.push_warning("ik_failure")
        operator.report_warnings()
        robot.push_warning("ik_failure")
        operator.report_warnings()
        robot.push_warning("late_action")
        operator.report_warnings()
        self.assertEqual(lines.count("[warning] ik_failure"), 1)
        self.assertEqual(lines.count("[warning] late_action"), 1)


class TestPacer(unittest.TestCase):
    def test_client_cadence_sleeps_to_a_drift_free_grid(self) -> None:
        clock = FakeClock()
        pacer = core.Pacer(10.0, client_paced=True, clock=clock, sleep=clock.sleep)
        for _ in range(3):
            clock.advance(0.02)
            self.assertAlmostEqual(pacer.wait(), 0.08)
        self.assertEqual(len(clock.sleeps), 3)
        self.assertAlmostEqual(clock.now, 0.3)

    def test_client_cadence_skips_a_missed_deadline_without_a_burst(self) -> None:
        clock = FakeClock()
        pacer = core.Pacer(10.0, client_paced=True, clock=clock, sleep=clock.sleep)
        clock.advance(0.5)
        self.assertEqual(pacer.wait(), 0.0)
        self.assertEqual(clock.sleeps, [])
        clock.advance(0.02)
        self.assertAlmostEqual(pacer.wait(), 0.08)

    def test_clock_cadence_never_sleeps(self) -> None:
        clock = FakeClock(5.0)
        pacer = core.Pacer(15.0, client_paced=False, clock=clock, sleep=clock.sleep)
        for _ in range(5):
            self.assertEqual(pacer.wait(), 0.0)
        self.assertEqual(clock.sleeps, [])
        self.assertEqual(clock.now, 5.0)


if __name__ == "__main__":
    unittest.main()
