"""Handshake, manifest delivery, and session ownership (contract §3, §9, §11)."""

from __future__ import annotations

from neodroid_protocol import dumps
from neodroid_protocol.manifest import manifest_from_dict, validate_manifest

from tests.support import StationTestCase, hello_message, receive_message


class TestHandshake(StationTestCase):
    async def test_welcome_carries_a_valid_manifest(self) -> None:
        websocket = await self.connect()
        welcome = await self.hello(websocket)
        self.assertEqual(welcome["type"], "welcome")
        self.assertEqual(welcome["api_version"], "1.0")
        self.assertIsInstance(welcome["session_id"], str)
        self.assertTrue(welcome["session_id"])
        self.assertEqual(welcome["server"]["name"], "artoo")
        manifest = manifest_from_dict(welcome["manifest"])
        self.assertEqual(manifest, self.manifest)
        self.assertEqual(validate_manifest(manifest), [])

    async def test_incompatible_major_version_is_rejected(self) -> None:
        websocket = await self.connect()
        await websocket.send(dumps(hello_message("2.0")))
        await self.expect_error(websocket, "api_version")

    async def test_garbage_version_is_rejected(self) -> None:
        websocket = await self.connect()
        await websocket.send(dumps(hello_message("not-a-version")))
        await self.expect_error(websocket, "api_version")

    async def test_first_message_must_be_hello(self) -> None:
        websocket = await self.connect()
        await websocket.send(dumps({"type": "reset", "seq": 0}))
        await self.expect_error(websocket, "protocol")

    async def test_malformed_json_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await websocket.send("{not json")
        await self.expect_error(websocket, "protocol")


class TestRequestValidation(StationTestCase):
    async def test_unknown_message_type_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "teleport", "seq": 0}))
        await self.expect_error(websocket, "protocol")

    async def test_duplicate_hello_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps(hello_message()))
        await self.expect_error(websocket, "protocol")

    async def test_missing_seq_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "reset"}))
        await self.expect_error(websocket, "protocol")

    async def test_negative_seq_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "reset", "seq": -1}))
        await self.expect_error(websocket, "protocol")

    async def test_binary_client_message_is_a_protocol_error(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(b"\x00\x01")
        await self.expect_error(websocket, "protocol")

    async def test_close_replies_closed_then_closes(self) -> None:
        websocket = await self.connect()
        await self.hello(websocket)
        await websocket.send(dumps({"type": "close"}))
        reply = await receive_message(websocket)
        self.assertEqual(reply, {"type": "closed"})
        await self.expect_closed(websocket)


class TestSessionOwnership(StationTestCase):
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
