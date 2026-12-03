"""Exception hierarchy and wire-code mapping (contract §8, §11)."""

from __future__ import annotations

import unittest

import threepio
from threepio.exceptions import error_from_message


class TestHierarchy(unittest.TestCase):
    def test_every_error_derives_from_the_base(self) -> None:
        for name in (
            "ThreepioError",
            "Disconnected",
            "SessionBusy",
            "ProtocolError",
            "ActionTimeout",
            "StationError",
        ):
            exception = getattr(threepio, name)
            self.assertTrue(issubclass(exception, Exception), name)
        for name in ("Disconnected", "SessionBusy", "ProtocolError", "ActionTimeout", "StationError"):
            self.assertTrue(issubclass(getattr(threepio, name), threepio.ThreepioError), name)

    def test_station_error_carries_the_wire_fields(self) -> None:
        error = threepio.StationError("internal", "station bug", False)
        self.assertEqual(error.code, "internal")
        self.assertEqual(error.message, "station bug")
        self.assertFalse(error.recoverable)


class TestErrorMapping(unittest.TestCase):
    def test_session_busy_maps_to_session_busy(self) -> None:
        message = {"type": "error", "code": "session_busy", "message": "busy", "recoverable": False}
        self.assertIsInstance(error_from_message(message), threepio.SessionBusy)

    def test_protocol_codes_map_to_protocol_error(self) -> None:
        for code in ("api_version", "protocol", "invalid_action"):
            message = {"type": "error", "code": code, "message": "bad", "recoverable": False}
            self.assertIsInstance(error_from_message(message), threepio.ProtocolError, code)

    def test_action_timeout_maps_to_action_timeout(self) -> None:
        message = {"type": "error", "code": "action_timeout", "message": "slow", "recoverable": False}
        self.assertIsInstance(error_from_message(message), threepio.ActionTimeout)

    def test_remaining_codes_map_to_station_error(self) -> None:
        for code in ("internal", "closed", "something_new"):
            message = {"type": "error", "code": code, "message": "fault", "recoverable": False}
            error = error_from_message(message)
            self.assertIsInstance(error, threepio.StationError, code)
            self.assertEqual(error.code, code)
            self.assertEqual(error.message, "fault")
            self.assertFalse(error.recoverable)

    def test_malformed_error_message_is_a_protocol_error(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            error_from_message({"type": "error", "message": "no code"})
        with self.assertRaises(threepio.ProtocolError):
            error_from_message({"type": "error", "code": 7, "message": "bad code"})
        with self.assertRaises(threepio.ProtocolError):
            error_from_message({"type": "error", "code": "internal", "recoverable": "no"})


if __name__ == "__main__":
    unittest.main()
