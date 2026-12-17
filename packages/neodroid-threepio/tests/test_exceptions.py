"""Exception hierarchy and wire-code mapping (contract §8, §11)."""

from __future__ import annotations

import unittest

import threepio
from threepio.exceptions import error_from_message, recording_error_from_message


class TestHierarchy(unittest.TestCase):
    def test_every_error_derives_from_the_base(self) -> None:
        for name in (
            "ThreepioError",
            "Disconnected",
            "SessionBusy",
            "ProtocolError",
            "ActionTimeout",
            "StationError",
            "RecordingError",
            "DatasetError",
        ):
            exception = getattr(threepio, name)
            self.assertTrue(issubclass(exception, Exception), name)
        for name in (
            "Disconnected",
            "SessionBusy",
            "ProtocolError",
            "ActionTimeout",
            "StationError",
            "RecordingError",
            "DatasetError",
        ):
            self.assertTrue(issubclass(getattr(threepio, name), threepio.ThreepioError), name)

    def test_recording_error_carries_code_and_message(self) -> None:
        error = threepio.RecordingError("insufficient_space", "disk almost full")
        self.assertEqual(error.code, "insufficient_space")
        self.assertEqual(error.message, "disk almost full")
        self.assertTrue(error.recoverable)
        self.assertIn("insufficient_space", str(error))

    def test_dataset_error_carries_the_http_status(self) -> None:
        error = threepio.DatasetError("dataset not found", status=404)
        self.assertEqual(error.message, "dataset not found")
        self.assertEqual(error.status, 404)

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
        for code in ("api_version", "protocol", "invalid_action", "unsupported_mode"):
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

    def test_recording_error_message_maps_to_recording_error(self) -> None:
        message = {"type": "recording_error", "request_seq": 4, "code": "dataset_error", "message": "disk full"}
        error = recording_error_from_message(message)
        self.assertIsInstance(error, threepio.RecordingError)
        self.assertEqual((error.code, error.message), ("dataset_error", "disk full"))

    def test_malformed_recording_error_message_is_a_protocol_error(self) -> None:
        for message in (
            {"type": "recording_error", "request_seq": 4, "message": "no code"},
            {"type": "recording_error", "request_seq": 4, "code": 7, "message": "bad code"},
            {"type": "recording_error", "code": "dataset_error", "message": "no seq"},
        ):
            with self.assertRaises(threepio.ProtocolError):
                recording_error_from_message(message)

    def test_malformed_error_message_is_a_protocol_error(self) -> None:
        with self.assertRaises(threepio.ProtocolError):
            error_from_message({"type": "error", "message": "no code"})
        with self.assertRaises(threepio.ProtocolError):
            error_from_message({"type": "error", "code": 7, "message": "bad code"})
        with self.assertRaises(threepio.ProtocolError):
            error_from_message({"type": "error", "code": "internal", "recoverable": "no"})


if __name__ == "__main__":
    unittest.main()
