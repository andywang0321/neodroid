"""request/response assembly: reset, step, observations (contract §4, §11)."""

from __future__ import annotations

import unittest

import numpy as np
from threepio.robot import Robot

from . import support


def make_robot(transport: support.ScriptedTransport, **options: object) -> Robot:
    return support.make_robot(transport, **options)


def reset_script(**fields: object) -> list[str | bytes]:
    return [support.welcome_message(), *support.observation_script(0, tick=0, **fields)]


class TestReset(unittest.TestCase):
    def test_reset_assembles_the_reset_observation(self) -> None:
        transport = support.ScriptedTransport(reset_script(dt_ns=0))
        with make_robot(transport) as robot:
            obs = robot.reset()
        self.assertEqual(transport.sent_messages[1], {"type": "reset", "seq": 0})
        self.assertEqual(obs["neodroid/tick"], 0)
        self.assertEqual(obs["neodroid/request_seq"], 0)
        self.assertEqual(obs["neodroid/dt_ns"], 0)
        self.assertEqual(obs["neodroid/prev_action_seq"], -1)
        self.assertEqual(obs["neodroid/prev_action_t_apply_ns"], -1)

    def test_observation_values_have_the_manifest_dtype_and_shape(self) -> None:
        transport = support.ScriptedTransport(reset_script())
        with make_robot(transport) as robot:
            obs = robot.reset()
        joints = obs["observation/joint_position"]
        self.assertIsInstance(joints, np.ndarray)
        self.assertEqual(joints.shape, (7,))
        self.assertEqual(joints.dtype, np.float32)
        np.testing.assert_allclose(joints, support.default_values()["observation/joint_position"])
        self.assertEqual(obs["observation/gripper_position"].shape, (1,))
        self.assertEqual(obs["observation/joint_velocity"].shape, (7,))

    def test_joint_target_passes_through_the_four_value_observation(self) -> None:
        transport = support.ScriptedTransport(reset_script())
        with make_robot(transport) as robot:
            obs = robot.reset()
        self.assertEqual(len(robot.manifest.observations), 4)
        target = obs["observation/joint_target"]
        self.assertIsInstance(target, np.ndarray)
        self.assertEqual((target.shape, target.dtype), ((7,), np.float32))
        np.testing.assert_allclose(target, support.default_values()["observation/joint_target"])

    def test_images_are_uint8_hwc_arrays(self) -> None:
        transport = support.ScriptedTransport(reset_script())
        with make_robot(transport) as robot:
            obs = robot.reset()
        for key in ("observation/wrist_image_left", "observation/exterior_image_1_left"):
            image = obs[key]
            self.assertIsInstance(image, np.ndarray)
            self.assertEqual(image.shape, (support.CAMERA_HEIGHT, support.CAMERA_WIDTH, 3))
            self.assertEqual(image.dtype, np.uint8)
            self.assertTrue((image == 7).all())

    def test_diagnostics_are_python_ints(self) -> None:
        transport = support.ScriptedTransport(reset_script())
        with make_robot(transport) as robot:
            obs = robot.reset()
        for key in support.NEXT_OBS_KEYS:
            self.assertIs(type(obs[key]), int, key)
        self.assertEqual(obs["neodroid/t_capture_ns"], 123456789)


class TestStep(unittest.TestCase):
    def ready_script(self, steps: int = 1) -> list[str | bytes]:
        script = [support.welcome_message(), *support.observation_script(0, tick=0)]
        for tick in range(1, steps + 1):
            script += support.observation_script(tick, tick=tick)
        return script

    def test_step_sends_the_action_and_returns_the_next_observation(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            obs = robot.step([0.1] * 8)
        message = transport.sent_messages[2]
        self.assertEqual(message, {"type": "step", "seq": 1, "action": [0.1] * 8, "action_mode": "joint_velocity"})
        self.assertEqual(obs["neodroid/tick"], 1)
        self.assertEqual(obs["neodroid/request_seq"], 1)
        self.assertEqual(obs["neodroid/prev_action_seq"], 1)
        self.assertEqual(obs["neodroid/prev_action_t_apply_ns"], 123450000)

    def test_step_accepts_a_plain_list_of_eight_floats(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            robot.step([0.0] * 8)
        self.assertEqual(transport.sent_messages[2]["action"], [0.0] * 8)
        self.assertEqual(transport.sent_messages[2]["action_mode"], "joint_velocity")

    def test_step_none_sends_a_null_action_without_a_mode(self) -> None:
        script = [support.welcome_message(), *support.observation_script(0, tick=0)]
        script += support.observation_script(1, tick=1, prev_action=None)
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            robot.reset()
            obs = robot.step(None)
        message = transport.sent_messages[2]
        self.assertEqual(message, {"type": "step", "seq": 1, "action": None})
        self.assertNotIn("action_mode", message)
        self.assertEqual(obs["neodroid/prev_action_seq"], -1)

    def test_step_none_ignores_the_mode_argument(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            robot.step(None, action_mode="cartesian_velocity")
        self.assertEqual(transport.sent_messages[2], {"type": "step", "seq": 1, "action": None})

    def test_step_accepts_the_joint_named_dict(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            robot.step({"arm.joint_velocity": [0.0] * 7, "gripper.position": 0.5})
        message = transport.sent_messages[2]
        self.assertEqual(message["action"], [0.0] * 7 + [0.5])
        self.assertEqual(message["action_mode"], "joint_velocity")

    def test_step_sends_cartesian_mode_explicitly(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            robot.step([0.1] * 7, action_mode="cartesian_velocity")
        self.assertEqual(
            transport.sent_messages[2],
            {"type": "step", "seq": 1, "action": [0.1] * 7, "action_mode": "cartesian_velocity"},
        )

    def test_step_accepts_a_numpy_cartesian_vector(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            robot.step(np.array([0.25] * 7, dtype=np.float32), action_mode="cartesian_velocity")
        message = transport.sent_messages[2]
        self.assertEqual(message["action"], [0.25] * 7)
        self.assertEqual(message["action_mode"], "cartesian_velocity")

    def test_step_accepts_the_cartesian_named_dict(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            robot.step({"arm.cartesian_velocity": [0.2] * 6, "gripper.position": 0.25})
        message = transport.sent_messages[2]
        self.assertEqual(message["action"], [0.2] * 6 + [0.25])
        self.assertEqual(message["action_mode"], "cartesian_velocity")

    def test_explicit_joint_mode_travels_on_the_wire(self) -> None:
        transport = support.ScriptedTransport(self.ready_script())
        with make_robot(transport) as robot:
            robot.reset()
            robot.step([0.0] * 8, action_mode="joint_velocity")
        self.assertEqual(transport.sent_messages[2]["action_mode"], "joint_velocity")

    def test_an_extra_advertised_mode_uses_its_declared_shape(self) -> None:
        manifest = support.manifest_dict()
        manifest["action_modes"]["custom"] = {
            "shape": [3],
            "dtype": "float32",
            "names": ["a", "b", "gripper_position"],
            "frame": "base",
            "normalization": "max_abs",
            "scales": [0.1, 0.1],
        }
        script = [support.welcome_message(manifest), *support.observation_script(0, tick=0)]
        script += support.observation_script(1, tick=1)
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            robot.reset()
            robot.step([0.1, 0.2, 0.3], action_mode="custom")
        message = transport.sent_messages[2]
        self.assertEqual(message["action"], [0.1, 0.2, 0.3])
        self.assertEqual(message["action_mode"], "custom")

    def test_a_session_can_mix_modes_step_by_step(self) -> None:
        transport = support.ScriptedTransport(self.ready_script(steps=2))
        with make_robot(transport) as robot:
            robot.reset()
            robot.step([0.0] * 8)
            robot.step([0.1] * 7, action_mode="cartesian_velocity")
        steps = [message for message in transport.sent_messages if message["type"] == "step"]
        self.assertEqual([message["action_mode"] for message in steps], ["joint_velocity", "cartesian_velocity"])
        self.assertEqual((len(steps[0]["action"]), len(steps[1]["action"])), (8, 7))

    def test_twenty_steps_increment_ticks(self) -> None:
        script = [support.welcome_message(), *support.observation_script(0, tick=0)]
        for tick in range(1, 21):
            script += support.observation_script(tick, tick=tick)
        transport = support.ScriptedTransport(script)
        with make_robot(transport) as robot:
            ticks = [robot.reset()["neodroid/tick"]]
            for _ in range(20):
                ticks.append(robot.step([0.0] * 8)["neodroid/tick"])
        self.assertEqual(ticks, list(range(21)))
        step_seqs = [message["seq"] for message in transport.sent_messages if message["type"] == "step"]
        self.assertEqual(step_seqs, list(range(1, 21)))


if __name__ == "__main__":
    unittest.main()
