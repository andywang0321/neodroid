"""Tests for examples/teleop_tuning.py: Tuning, the profile and the loopback page."""

from __future__ import annotations

import json
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from tests.teleop_support import load_teleop

teleop = load_teleop()
import teleop_tuning  # noqa: E402 - loaded by load_teleop into sys.modules
from teleop_core import DeviceState  # noqa: E402

core = teleop.core


class TestTuning(unittest.TestCase):
    def test_default_is_identity(self) -> None:
        state = DeviceState(x=0.5, y=-0.4, z=0.3, roll=0.2, pitch=-0.1, yaw=0.6)
        self.assertEqual(teleop_tuning.Tuning().apply(state), [0.5, -0.4, 0.3, 0.2, -0.1, 0.6])

    def test_sources_swap_axes_and_signs_flip_them(self) -> None:
        tuning = teleop_tuning.Tuning(sources=(1, 0, 2, 4, 3, 5), signs=(-1, 1, 1, 1, 1, -1), deadband=0.0)
        state = DeviceState(x=0.5, y=-0.4, z=0.3, roll=0.2, pitch=-0.1, yaw=0.6)
        self.assertEqual(tuning.apply(state), [0.4, 0.5, 0.3, -0.1, 0.2, -0.6])

    def test_gain_scales_each_triple(self) -> None:
        tuning = teleop_tuning.Tuning(linear_gain=0.25, angular_gain=0.5, deadband=0.0)
        state = DeviceState(x=0.8, y=-0.4, z=0.0, roll=0.4, pitch=0.0, yaw=-0.6)
        self.assertEqual(tuning.apply(state), [0.2, -0.1, 0.0, 0.2, 0.0, -0.3])

    def test_deadband_zeroes_inside_the_boundary(self) -> None:
        tuning = teleop_tuning.Tuning(deadband=0.05)
        state = DeviceState(x=0.05, y=0.051, z=-0.05, roll=0.0, pitch=-0.051, yaw=0.5)
        self.assertEqual(tuning.apply(state), [0.0, 0.051, 0.0, 0.0, -0.051, 0.5])

    def test_dict_round_trip(self) -> None:
        tuning = teleop_tuning.Tuning(
            sources=(1, 0, 2, 3, 4, 5), signs=(1, -1, 1, 1, -1, 1), deadband=0.1, linear_gain=0.5
        )
        self.assertEqual(teleop_tuning.Tuning.from_dict(tuning.to_dict()), tuning)

    def test_bad_dicts_raise_value_error(self) -> None:
        for data in (
            {"sources": [0, 1, 2]},
            {"sources": [0, 0, 0, 0, 0, 9]},
            {"signs": [1, 1, 1, 1, 1, 2]},
            {"deadband": 1.0},
            {"linear_gain": 0.0},
            {"angular_gain": 5.0},
            [],
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                teleop_tuning.Tuning.from_dict(data)

    def test_from_options_uses_invert_and_deadband(self) -> None:
        options = core.Options(invert=frozenset({"x", "rz"}), deadband=0.02)
        tuning = teleop_tuning.tuning_from_options(options)
        self.assertEqual(tuning.signs, (-1, 1, 1, 1, 1, -1))
        self.assertEqual(tuning.deadband, 0.02)

    def test_tune_box_holds_the_current_tuning(self) -> None:
        box = teleop_tuning.TuneBox(teleop_tuning.Tuning())
        tuning = teleop_tuning.Tuning(deadband=0.2)
        box.set(tuning)
        self.assertIs(box.get(), tuning)

    def test_profile_round_trip_and_missing_file(self) -> None:
        tuning = teleop_tuning.Tuning(signs=(-1, 1, 1, 1, 1, 1), angular_gain=0.5)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "teleop.json"
            teleop_tuning.save_profile(path, tuning)
            self.assertEqual(teleop_tuning.load_profile(path), tuning)
            self.assertIsNone(teleop_tuning.load_profile(Path(tmp) / "missing.json"))
            path.write_text("not json")
            self.assertIsNone(teleop_tuning.load_profile(path))


def _get(url: str) -> tuple[int, Any]:
    try:
        with urllib.request.urlopen(url, timeout=5) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()


def _post(url: str, payload: object) -> tuple[int, Any]:
    request = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}, method="POST"
    )
    try:
        with urllib.request.urlopen(request, timeout=5) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return exc.code, json.loads(exc.read())


class TestTuningPage(unittest.TestCase):
    def setUp(self) -> None:
        self.box = teleop_tuning.TuneBox(teleop_tuning.Tuning())
        self.raw = core.DeviceState(x=0.25, pitch=-0.5)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.profile = str(Path(self.tmp.name) / "teleop.json")
        self.server = teleop_tuning.serve(self.box, 0, raw=lambda: self.raw, profile=self.profile)
        self.addCleanup(self.server.shutdown)
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def test_page_and_state(self) -> None:
        status, body = _get(self.base + "/")
        self.assertEqual(status, 200)
        self.assertIn(b"SpaceMouse", body)
        status, body = _get(self.base + "/api/state")
        self.assertEqual(status, 200)
        state = json.loads(body)
        self.assertEqual(state["tuning"]["sources"], [0, 1, 2, 3, 4, 5])
        self.assertEqual(state["raw"]["x"], 0.25)
        self.assertEqual(state["raw"]["pitch"], -0.5)

    def test_post_applies_and_saves_the_profile(self) -> None:
        payload = {
            "sources": [1, 0, 2, 3, 4, 5],
            "signs": [-1, 1, 1, 1, 1, 1],
            "deadband": 0.1,
            "linear_gain": 0.5,
            "angular_gain": 0.5,
        }
        status, body = _post(self.base + "/api/tuning", payload)
        self.assertEqual(status, 200)
        self.assertEqual(body["tuning"]["sources"], [1, 0, 2, 3, 4, 5])
        self.assertEqual(self.box.get().deadband, 0.1)
        self.assertEqual(teleop_tuning.load_profile(self.profile), self.box.get())

    def test_post_rejects_an_invalid_tuning(self) -> None:
        status, body = _post(self.base + "/api/tuning", {"sources": [0, 1, 2]})
        self.assertEqual(status, 400)
        self.assertIn("error", body)
        self.assertEqual(self.box.get(), teleop_tuning.Tuning())

    def test_page_has_the_apply_flow_and_matching_ids(self) -> None:
        status, body = _get(self.base + "/")
        self.assertEqual(status, 200)
        text = body.decode()
        for element_id in ("deadbandv", "linear_gainv", "angular_gainv", "apply", "map", "raw"):
            self.assertIn(f'id="{element_id}"', text)
        self.assertIn("Apply changes", text)
        self.assertIn("onclick", text)

    def test_unknown_paths_are_404(self) -> None:
        self.assertEqual(_get(self.base + "/nope")[0], 404)
        self.assertEqual(_post(self.base + "/nope", {})[0], 404)


class TestOperatorTuningHook(unittest.TestCase):
    def test_operator_reads_the_tuning_callable_each_tick(self) -> None:
        robot = SimpleNamespace(step=lambda action, action_mode="": None)
        box = teleop_tuning.TuneBox(teleop_tuning.Tuning())
        operator = core.Operator(robot, core.Options(), tuning=box.get)
        state = core.DeviceState(x=0.5)
        self.assertEqual(operator.action_for(state)[:3], [0.5, 0.0, 0.0])
        box.set(teleop_tuning.Tuning(signs=(-1, 1, 1, 1, 1, 1)))
        self.assertEqual(operator.action_for(state)[:3], [-0.5, 0.0, 0.0])


if __name__ == "__main__":
    unittest.main()
