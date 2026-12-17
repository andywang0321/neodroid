"""The shared session driven by the hardware station and local protocol doubles.

In-process end-to-end tests: the real ``HardwareStation`` mapping with local
doubles for the frozen ``ArmPort``/``CameraPort``/``GripperPort`` interfaces.
"""

from __future__ import annotations

import unittest
from contextlib import AsyncExitStack
from typing import Any

import numpy as np
import websockets
from artoo import droid
from artoo.cli import session_timing, station_settings
from artoo.hardware.contract import HardwareFault
from artoo.manifest import build_station_manifest
from artoo.session import Session, SingleSessionServer
from artoo.station import HardwareStation, droid_collision_thresholds, droid_gains
from neodroid_protocol import dumps, manifest_to_dict
from websockets.asyncio.client import ClientConnection
from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed

from tests.doubles import local_ports, station_config
from tests.support import free_port, hello_message, read_observation, receive_message

ZERO_ACTION = [0.0] * 8


class StationSessionCase(unittest.IsolatedAsyncioTestCase):
    """Serves the hardware station through the shared session on an ephemeral port."""

    async def asyncSetUp(self) -> None:
        self.ports = local_ports()
        for camera in self.ports.cameras.values():
            camera.open()
        self.config = station_config(port=free_port())
        self.manifest = build_station_manifest(self.config)
        self.station = HardwareStation(
            self.ports.arm,
            self.ports.cameras,
            self.ports.gripper,
            station_settings(self.config),
        )
        server = SingleSessionServer(self._new_session)
        self._stack = AsyncExitStack()
        self.server = await self._stack.enter_async_context(
            serve(server.handler, "127.0.0.1", 0, ping_interval=None, ping_timeout=None)
        )
        self.port = int(self.server.sockets[0].getsockname()[1])

    async def asyncTearDown(self) -> None:
        await self._stack.aclose()
        self.station.close()

    def _new_session(self) -> Session:
        return Session(self.station, manifest_to_dict(self.manifest), session_timing(self.config))

    async def connect(self) -> ClientConnection:
        websocket = await websockets.connect(f"ws://127.0.0.1:{self.port}", ping_interval=None)
        self.addAsyncCleanup(websocket.close)
        return websocket

    async def hello(self, websocket: ClientConnection) -> dict[str, Any]:
        await websocket.send(dumps(hello_message()))
        return await receive_message(websocket)

    async def reset(self, websocket: ClientConnection, seq: int = 0) -> Any:
        await websocket.send(dumps({"type": "reset", "seq": seq}))
        return await read_observation(websocket, self.manifest)

    async def step(self, websocket: ClientConnection, seq: int, action: Any) -> Any:
        await websocket.send(dumps({"type": "step", "seq": seq, "action": action}))
        return await read_observation(websocket, self.manifest)

    async def spec(self, websocket: ClientConnection, seq: int) -> dict[str, Any]:
        await websocket.send(dumps({"type": "spec", "seq": seq}))
        return await receive_message(websocket)

    async def expect_error(self, websocket: ClientConnection, code: str, recoverable: bool = False) -> dict[str, Any]:
        message = await receive_message(websocket)
        self.assertEqual(message["type"], "error")
        self.assertEqual(message["code"], code)
        self.assertEqual(message["recoverable"], recoverable)
        with self.assertRaises(ConnectionClosed):
            await websocket.recv()
        return message


class TestReset(StationSessionCase):
    async def test_reset_sends_the_m0_observation_and_droid_setup(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        observation = await self.reset(websocket)
        self.assertEqual(observation.data["tick"], 0)
        self.assertIsNone(observation.data["prev_action"])
        self.assertEqual(observation.data["dt_ns"], 0)
        self.assertEqual(list(observation.data["values"]), list(self.manifest.observations))
        self.assertEqual(
            observation.data["values"]["observation/joint_position"],
            [float(value) for value in droid.RESET_JOINTS],
        )
        self.assertEqual(observation.data["values"]["observation/gripper_position"], [0.0])

    async def test_reset_sends_two_rgb8_frames(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        observation = await self.reset(websocket)
        self.assertEqual(len(observation.frames), 2)
        for entry, header in zip(observation.data["images"], observation.frames):
            self.assertEqual((entry["width"], entry["height"]), (320, 180))
            self.assertEqual(entry["bytes"], 320 * 180 * 3)
            self.assertEqual(header.obs_seq, 0)
            image = np.frombuffer(observation.images[header.key], dtype=np.uint8)
            self.assertEqual(image.shape, (320 * 180 * 3,))

    async def test_reset_commands_the_arm_and_gripper(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        arm = self.ports.arm
        calls = [call for call in arm.calls if call != "read"]
        self.assertEqual(calls, ["stop_impedance", "recover", "set_collision_behavior", "move_to", "start_impedance"])
        self.assertEqual((arm.collision, arm.gains), (droid_collision_thresholds(), droid_gains()))
        self.assertEqual(len(arm.moves), 1)
        self.assertEqual(arm.moves[0][1], 0.1)
        self.assertTrue(np.allclose(arm.moves[0][0], droid.RESET_JOINTS))
        self.assertEqual(self.ports.gripper.commands, [0.0])

    async def test_reset_fault_maps_to_hardware_fault(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        self.ports.arm.faults["recover"] = HardwareFault("reflex", "robot needs recovery")
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        message = await self.expect_error(websocket, "hardware_fault", recoverable=True)
        self.assertIn("robot needs recovery", message["message"])


class TestStep(StationSessionCase):
    async def test_step_sends_the_droid_target_from_the_measured_state(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        action = [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        observation = await self.step(websocket, 1, action)
        expected = droid.target_from_action(droid.RESET_JOINTS, tuple(action))
        self.assertTrue(np.allclose(self.ports.arm.targets[-1], expected), self.ports.arm.targets[-1])
        self.assertGreater(observation.data["values"]["observation/joint_position"][0], droid.RESET_JOINTS[0])
        self.assertEqual(observation.data["values"]["observation/gripper_position"], [1.0])
        self.assertEqual(self.ports.gripper.commands[-1], 1.0)
        self.assertGreater(observation.data["dt_ns"], 0)
        self.assertEqual(observation.data["prev_action"]["seq"], 1)
        self.assertGreater(observation.data["prev_action"]["t_apply_ns"], 0)

    async def test_hold_action_reuses_the_previous_target(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await self.step(websocket, 1, [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        first_target = self.ports.arm.targets[-1].copy()
        commands = list(self.ports.gripper.commands)
        observation = await self.step(websocket, 2, None)
        self.assertTrue(np.allclose(self.ports.arm.targets[-1], first_target))
        self.assertEqual(self.ports.gripper.commands, commands)
        self.assertEqual(observation.data["prev_action"]["seq"], 2)

    async def test_step_before_reset_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "step", "seq": 0, "action": ZERO_ACTION}))
        await self.expect_error(websocket, "protocol")

    async def test_wrong_length_action_is_invalid(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await websocket.send(dumps({"type": "step", "seq": 1, "action": ZERO_ACTION[:7]}))
        await self.expect_error(websocket, "invalid_action")

    async def test_target_outside_the_joint_limits_is_invalid(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        self.ports.arm.q = np.array(droid.JOINT_LIMITS[:, 1] - 0.001)
        await websocket.send(dumps({"type": "step", "seq": 1, "action": [1.0] * 8}))
        message = await self.expect_error(websocket, "invalid_action")
        self.assertIn("joint limits", message["message"])

    async def test_robot_reflex_ends_the_session(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        self.ports.arm.error_code = 1
        await websocket.send(dumps({"type": "step", "seq": 1, "action": ZERO_ACTION}))
        message = await self.expect_error(websocket, "hardware_fault", recoverable=True)
        self.assertIn("reflex", message["message"])

    async def test_arm_command_fault_ends_the_session(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        self.ports.arm.faults["set_target"] = HardwareFault("command", "servo down")
        await websocket.send(dumps({"type": "step", "seq": 1, "action": ZERO_ACTION}))
        message = await self.expect_error(websocket, "hardware_fault", recoverable=True)
        self.assertIn("servo down", message["message"])

    async def test_camera_frame_mismatch_ends_the_session(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        self.ports.cameras["observation/wrist_image_left"].frame_shape = (10, 10, 3)
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        message = await self.expect_error(websocket, "hardware_fault", recoverable=True)
        self.assertIn("frame shape", message["message"])


class TestSpec(StationSessionCase):
    async def test_spec_fields_match_the_m0_contract(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        for tick in range(1, 4):
            await self.step(websocket, tick, ZERO_ACTION)
        spec = await self.spec(websocket, 4)
        data = spec["data"]
        self.assertEqual(
            set(data),
            {
                "control_rate_hz",
                "achieved_rate_hz",
                "n_ticks",
                "late_actions",
                "action_normalizations",
                "tick_jitter_ms",
                "cadence",
                "lifecycle",
                "recording",
                "build",
            },
        )
        self.assertEqual(data["control_rate_hz"], 100.0)
        self.assertEqual(data["cadence"], "clock")
        self.assertEqual(data["n_ticks"], 3)
        self.assertGreater(data["achieved_rate_hz"], 0.0)
        self.assertGreaterEqual(data["tick_jitter_ms"], 0.0)
        self.assertEqual(data["action_normalizations"], 0)
        self.assertEqual(data["build"], {"artoo": "0.1.0", "protocol": "2.0"})

    async def test_normalized_actions_are_counted(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await self.step(websocket, 1, [2.0] * 8)
        await self.step(websocket, 2, [0.5] * 8)
        spec = await self.spec(websocket, 3)
        self.assertEqual(spec["data"]["action_normalizations"], 1)


class TestOwnershipAndShutdown(StationSessionCase):
    async def test_second_client_gets_session_busy(self) -> None:
        first = await self.connect()
        await self.hello(first)
        second = await self.connect()
        await self.expect_error(second, "session_busy")

    async def test_station_accepts_a_new_client_after_the_first_leaves(self) -> None:
        first = await self.connect()
        await self.hello(first)
        await first.close()
        second = await self.connect()
        welcome = await self.hello(second)
        self.assertEqual(welcome["type"], "welcome")

    async def test_cameras_are_read_on_every_observation(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        for tick in range(1, 4):
            await self.step(websocket, tick, ZERO_ACTION)
        for camera in self.ports.cameras.values():
            self.assertEqual(camera.reads, 4)


class TestClose(StationSessionCase):
    async def test_close_stops_impedance_and_releases_every_port(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        self.station.close()
        self.assertIn("stop_impedance", self.ports.arm.calls)
        self.assertFalse(self.ports.arm.impedance)
        self.assertTrue(self.ports.arm.closed)
        self.assertTrue(all(camera.closed for camera in self.ports.cameras.values()))
        self.assertTrue(self.ports.gripper.closed)


if __name__ == "__main__":
    unittest.main()
