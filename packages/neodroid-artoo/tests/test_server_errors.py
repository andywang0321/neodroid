"""Documented error paths and their wire codes (contract §8, §11)."""

from __future__ import annotations

from neodroid_protocol import dumps

from tests.support import StationTestCase

ZERO_ACTION = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]


class TestInvalidAction(StationTestCase):
    async def test_wrong_length_is_an_invalid_action(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await websocket.send(dumps({"type": "step", "seq": 1, "action": ZERO_ACTION[:7]}))
        await self.expect_error(websocket, "invalid_action")

    async def test_non_numeric_action_is_an_invalid_action(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await websocket.send(dumps({"type": "step", "seq": 1, "action": "open"}))
        await self.expect_error(websocket, "invalid_action")


class TestWrongOrder(StationTestCase):
    async def test_step_before_reset_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "step", "seq": 0, "action": ZERO_ACTION}))
        await self.expect_error(websocket, "protocol")

    async def test_step_without_an_action_field_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await websocket.send(dumps({"type": "step", "seq": 1}))
        await self.expect_error(websocket, "protocol")


class TestActionTimeout(StationTestCase):
    action_timeout_s = 0.15

    async def test_silent_client_is_closed_with_action_timeout(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await self.reset(websocket)
        await self.expect_error(websocket, "action_timeout")
