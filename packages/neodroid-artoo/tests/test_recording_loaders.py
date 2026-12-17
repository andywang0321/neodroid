"""Opt-in load-back with the real LeRobot loaders.

Set ``NEODROID_LEROBOT_V21_PYTHON`` to an interpreter with the pinned v2.1
lerobot (commit 0cf864870cf29f4738d3ade893e6fd13fbd7cdb5) and
``NEODROID_LEROBOT_V3_PYTHON`` to one with current lerobot main (v3.0). The
tests build a three-episode, two-session dataset with our writers, run the
real ``LeRobotDataset`` in a subprocess, and compare every loaded frame with
the fake frames that went in. Without the env vars the tests are skipped.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tests.recording_helpers import (
    CAMERA_KEYS,
    FPS,
    STRIPPED_KEYS,
    H,
    W,
    make_frame,
    open_writer,
    record_episode,
)

TASK_ZERO = "pick up the block"
TASK_ONE = "wipe the table"
_V21_PYTHON = os.environ.get("NEODROID_LEROBOT_V21_PYTHON", "")
_V3_PYTHON = os.environ.get("NEODROID_LEROBOT_V3_PYTHON", "")

_LOADER = r"""
import json, sys
from pathlib import Path
import numpy as np

mode, root = sys.argv[1], Path(sys.argv[2])
if mode == "v21":
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
    dataset = LeRobotDataset("local/test", root=root)
else:
    from lerobot.datasets import LeRobotDataset
    dataset = LeRobotDataset("local/test", root=root)

report = {
    "num_episodes": int(dataset.num_episodes),
    "num_frames": int(dataset.num_frames),
    "fps": int(dataset.fps),
    "features": sorted(dataset.features),
    "stats_keys": sorted(dataset.meta.stats),
    "stats_actions_mean": np.asarray(dataset.meta.stats["actions"]["mean"]).reshape(-1).tolist(),
    "items": [],
}
if mode == "v21":
    report["tasks"] = {str(k): v for k, v in dataset.meta.tasks.items()}
else:
    report["tasks"] = [str(name) for name in dataset.meta.tasks.index]
for index in range(len(dataset)):
    item = dataset[index]
    report["items"].append({
        "index": index,
        "episode_index": int(item["episode_index"]),
        "frame_index": int(item["frame_index"]),
        "task": item["task"],
        "actions": [float(v) for v in np.asarray(item["actions"]).reshape(-1)],
        "joint_position": [float(v) for v in np.asarray(item["joint_position"]).reshape(-1)],
        "success": float(item["success"]),
        "timestamp": float(item["timestamp"]),
        "image_shape": list(item["exterior_image_1_left"].shape),
        "image_means": [float(v) for v in item["exterior_image_1_left"].mean(dim=(1, 2))],
        "wrist_means": [float(v) for v in item["wrist_image_left"].mean(dim=(1, 2))],
    })
print("REPORT:" + json.dumps(report))
"""


def _plan() -> list[tuple[int, int, str, bool]]:
    return [(0, 5, TASK_ZERO, True), (1, 3, TASK_ONE, False), (2, 4, TASK_ZERO, True)]


def _build_dataset(root: Path, fmt: str) -> None:
    """Two episodes, close, then a third episode in a second session."""
    writer = open_writer(root, fmt)
    record_episode(writer, task=TASK_ZERO, frames=5, success=True)
    record_episode(writer, task=TASK_ONE, frames=3, success=False)
    writer.close()
    writer = open_writer(root, fmt)
    assert writer.begin_episode(TASK_ZERO) == 2
    for tick in range(4):
        writer.add_frame(make_frame(2, tick))
    writer.finish_episode(True)
    writer.close()


def _load_report(python: str, mode: str, dataset: Path, tmp: Path) -> dict:
    env = dict(os.environ)
    env.update(
        {
            "HF_HOME": str(tmp / "hf"),
            "HF_DATASETS_CACHE": str(tmp / "hf" / "datasets"),
            "XDG_CACHE_HOME": str(tmp / "cache"),
            "TMPDIR": str(tmp),
            "HF_HUB_OFFLINE": "1",
        }
    )
    completed = subprocess.run(
        [python, "-c", _LOADER, mode, str(dataset)], capture_output=True, text=True, env=env, timeout=600
    )
    if completed.returncode != 0:
        raise AssertionError(
            f"the real {mode} loader failed ({completed.returncode}):\n"
            f"{completed.stdout[-2000:]}\n{completed.stderr[-4000:]}"
        )
    for line in completed.stdout.splitlines():
        if line.startswith("REPORT:"):
            return json.loads(line[len("REPORT:") :])
    raise AssertionError(f"loader printed no report:\n{completed.stdout[-2000:]}\n{completed.stderr[-2000:]}")


def _assert_report(case: unittest.TestCase, report: dict) -> None:
    case.assertEqual(report["num_episodes"], 3)
    case.assertEqual(report["num_frames"], 12)
    case.assertEqual(report["fps"], 15)
    tasks = report["tasks"]
    if isinstance(tasks, list):
        tasks = {str(index): name for index, name in enumerate(tasks)}
    case.assertEqual(tasks, {"0": TASK_ZERO, "1": TASK_ONE})
    case.assertEqual(
        report["features"],
        sorted(
            [
                *STRIPPED_KEYS,
                "joint_position",
                "joint_velocity",
                "gripper_position",
                "actions",
                "success",
                "timestamp",
                "frame_index",
                "episode_index",
                "index",
                "task_index",
            ]
        ),
    )
    case.assertEqual(report["stats_keys"], report["features"])
    expected: list[dict] = []
    index = 0
    for episode, count, task, success in _plan():
        for tick in range(count):
            frame = make_frame(episode, tick)
            expected.append(
                {
                    "index": index,
                    "episode_index": episode,
                    "frame_index": tick,
                    "task": task,
                    "actions": frame.action.astype(np.float64).tolist(),
                    "joint_position": frame.observation["joint_position"].astype(np.float64).tolist(),
                    "success": 1.0 if success else 0.0,
                    "timestamp": tick / FPS,
                    "image_means": (frame.images[CAMERA_KEYS[0]][0, 0].astype(np.float64) / 255.0).tolist(),
                    "wrist_means": (frame.images[CAMERA_KEYS[1]][0, 0].astype(np.float64) / 255.0).tolist(),
                }
            )
            index += 1
    case.assertEqual(len(report["items"]), len(expected))
    for item, want in zip(report["items"], expected, strict=True):
        for field in ("index", "episode_index", "frame_index", "task", "success"):
            case.assertEqual(item[field], want[field], field)
        case.assertEqual(item["image_shape"], [3, H, W])
        np.testing.assert_allclose(item["actions"], want["actions"], rtol=1e-6, atol=1e-7)
        np.testing.assert_allclose(item["joint_position"], want["joint_position"], rtol=1e-6, atol=1e-7)
        case.assertAlmostEqual(item["timestamp"], want["timestamp"], places=6)
        np.testing.assert_allclose(item["image_means"], want["image_means"], atol=0.03)
        np.testing.assert_allclose(item["wrist_means"], want["wrist_means"], atol=0.03)
    all_actions = np.stack(
        [frame.action for _, count, _, _ in _plan() for frame in [make_frame(_, tick) for tick in range(count)]]
    ).astype(np.float64)
    np.testing.assert_allclose(report["stats_actions_mean"], all_actions.mean(axis=0), rtol=1e-5)


class TestRealLeRobotLoaders(unittest.TestCase):
    @unittest.skipUnless(_V21_PYTHON, "set NEODROID_LEROBOT_V21_PYTHON to run the pinned v2.1 loader")
    def test_v21_dataset_loads_with_real_lerobot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "datasets"
            _build_dataset(root, "v2.1")
            report = _load_report(_V21_PYTHON, "v21", root / "demo", Path(tmp))
        _assert_report(self, report)

    @unittest.skipUnless(_V3_PYTHON, "set NEODROID_LEROBOT_V3_PYTHON to run the current v3.0 loader")
    def test_v30_dataset_loads_with_real_lerobot(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "datasets"
            _build_dataset(root, "v3.0")
            report = _load_report(_V3_PYTHON, "v30", root / "demo", Path(tmp))
        _assert_report(self, report)


if __name__ == "__main__":
    unittest.main()
