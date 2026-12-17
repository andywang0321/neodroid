"""JSON message codec tests (contract §1, §3, §4, §10, §11)."""

from __future__ import annotations

import json
import unittest

from neodroid_protocol.codec import dumps, loads

from .support import sample_manifest_dict

CLIENT_MESSAGES: list[dict[str, object]] = [
    {
        "type": "hello",
        "api_version": "2.0",
        "client": {"name": "threepio", "version": "0.1.0"},
        "rate_hz": 15.0,
        "config": {"image_width": 320, "image_height": 180},
    },
    {"type": "reset", "seq": 0},
    {"type": "step", "seq": 1, "action_mode": "joint_velocity", "action": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    {"type": "step", "seq": 1, "action_mode": "cartesian_velocity", "action": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]},
    {"type": "step", "seq": 1, "action": None},
    {"type": "spec", "seq": 2},
    {"type": "record_start", "seq": 3, "dataset": "pick-block", "task": "pick up the block", "format": "v3.0"},
    {"type": "record_stop", "seq": 4, "outcome": "success"},
    {"type": "record_discard", "seq": 5},
    {"type": "close"},
]


def _server_messages() -> list[dict[str, object]]:
    return [
        {
            "type": "welcome",
            "api_version": "2.0",
            "session_id": "3f2c9a",
            "server": {"name": "artoo", "version": "0.1.0"},
            "manifest": sample_manifest_dict(),
        },
        {
            "type": "observation",
            "request_seq": 1,
            "data": {
                "tick": 1,
                "t_capture_ns": 123456789,
                "dt_ns": 66666667,
                "prev_action": {"seq": 1, "t_apply_ns": 123450000},
                "values": {"observation/joint_position": [0.0, -0.628]},
                "images": [
                    {
                        "key": "observation/wrist_image_left",
                        "t_capture_ns": 123456700,
                        "width": 320,
                        "height": 180,
                        "encoding": "rgb8",
                        "bytes": 172800,
                    }
                ],
                "warnings": ["late_action"],
            },
        },
        {"type": "status", "level": "warning", "code": "late_action", "message": "action arrived 21 ms late"},
        {
            "type": "spec_response",
            "request_seq": 2,
            "data": {
                "control_rate_hz": 15.0,
                "achieved_rate_hz": 14.97,
                "n_ticks": 120,
                "late_actions": 1,
                "action_normalizations": 0,
                "tick_jitter_ms": 1.4,
                "build": {"artoo": "0.1.0", "protocol": "2.0"},
            },
        },
        {"type": "error", "code": "session_busy", "message": "...", "recoverable": False},
        {
            "type": "record_started",
            "request_seq": 3,
            "data": {"dataset": "pick-block", "format": "v3.0", "task": "pick up the block", "episode_index": 0},
        },
        {
            "type": "record_stopped",
            "request_seq": 4,
            "data": {
                "dataset": "pick-block",
                "format": "v3.0",
                "episode_index": 0,
                "outcome": "success",
                "success": 1.0,
                "frames": 120,
            },
        },
        {
            "type": "record_discarded",
            "request_seq": 5,
            "data": {"dataset": "pick-block", "format": "v3.0", "episode_index": 1},
        },
        {"type": "recording_error", "request_seq": 6, "code": "not_recording", "message": "no recording is active"},
        {"type": "closed"},
    ]


SERVER_MESSAGES = _server_messages()


class TestRoundTrip(unittest.TestCase):
    def test_every_client_message_round_trips(self) -> None:
        for message in CLIENT_MESSAGES:
            with self.subTest(type=message["type"], seq=message.get("seq")):
                self.assertEqual(loads(dumps(message)), message)

    def test_every_server_message_round_trips(self) -> None:
        for message in SERVER_MESSAGES:
            with self.subTest(type=message["type"]):
                self.assertEqual(loads(dumps(message)), message)

    def test_dumps_emits_json_text(self) -> None:
        text = dumps({"type": "reset", "seq": 0})
        self.assertIsInstance(text, str)
        self.assertEqual(json.loads(text), {"type": "reset", "seq": 0})

    def test_loads_returns_dict(self) -> None:
        self.assertIsInstance(loads('{"type": "reset"}'), dict)

    def test_unicode_survives_round_trip(self) -> None:
        message = {"type": "status", "message": "café 观测"}
        self.assertEqual(loads(dumps(message)), message)

    def test_large_integers_survive_round_trip(self) -> None:
        message = {"type": "status", "value": 18446744073709551615}
        self.assertEqual(loads(dumps(message)), message)


class TestLoadsRejectsInvalid(unittest.TestCase):
    def test_invalid_json_raises_value_error(self) -> None:
        for text in ("", "{", "not json", '{"type": "reset",}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                loads(text)

    def test_non_object_json_raises_value_error(self) -> None:
        for text in ("[]", '["hello"]', '"hello"', "1", "null", "true"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                loads(text)

    def test_missing_type_raises_value_error(self) -> None:
        for text in ("{}", '{"seq": 0}', '{"manifest": {}}'):
            with self.subTest(text=text), self.assertRaises(ValueError):
                loads(text)

    def test_non_finite_constants_raise_value_error(self) -> None:
        for token in ("NaN", "Infinity", "-Infinity"):
            with self.subTest(token=token), self.assertRaises(ValueError):
                loads('{"type": "status", "value": ' + token + "}")

    def test_overflowing_float_raises_value_error(self) -> None:
        for text in (
            '{"type": "status", "value": 1e999}',
            '{"type": "status", "value": -1e999}',
            '{"type": "status", "value": [0.0, 1e400]}',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                loads(text)


class TestDumpsRejectsNonFinite(unittest.TestCase):
    def test_top_level_non_finite_rejected(self) -> None:
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value), self.assertRaises(ValueError):
                dumps({"type": "status", "value": value})

    def test_nested_non_finite_rejected(self) -> None:
        with self.assertRaises(ValueError):
            dumps({"type": "step", "action": [0.0, float("nan")]})


if __name__ == "__main__":
    unittest.main()
