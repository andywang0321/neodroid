#!/usr/bin/env python3
"""Load a neodroid dataset with the pinned openpi DROID data pipeline.

Run on the training machine inside the openpi environment (openpi 215abfb,
lerobot 0cf8648 = v2.1):

    cd ~/openpi
    .venv/bin/python ~/neodroid/scripts/openpi_droid_check.py \
        ~/datasets/pick-block local/pick-block

It loads the dataset with LeRobotDataset, applies the two-camera DROID repack
and ``DroidInputs`` (PI05), and builds one batched sample. It does not train.

The openpi ``LeRobotDROIDDataConfig`` repack still names
``observation/exterior_image_2_left``; the station records only two cameras.
Delete that line in ``src/openpi/training/config.py`` for the training run.
This check uses the two-camera mapping directly, so it works without the
patch.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("root", type=Path, help="dataset root directory (contains meta/)")
    parser.add_argument("repo_id", help="the id openpi would use, e.g. local/pick-block")
    parser.add_argument("--horizon", type=int, default=16, help="action chunk length to load (default 16)")
    parser.add_argument("--batch-size", type=int, default=2)
    args = parser.parse_args(argv)

    import numpy as np
    import torch
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from openpi import transforms as openpi_transforms
    from openpi.models import model as openpi_model
    from openpi.policies import droid_policy

    root = args.root.expanduser().resolve()
    meta = LeRobotDatasetMetadata(args.repo_id, root=root)
    fps = meta.fps
    print(f"dataset {args.repo_id}: {meta.total_episodes} episodes, {meta.total_frames} frames, {fps:g} fps")
    print("features:", sorted(meta.features))
    for key in ("exterior_image_1_left", "wrist_image_left", "joint_position", "gripper_position", "actions"):
        if key not in meta.features:
            print(f"ERROR: missing feature {key!r}", file=sys.stderr)
            return 1

    delta_timestamps = {"actions": [index / fps for index in range(args.horizon)]}
    dataset = LeRobotDataset(args.repo_id, root=root, delta_timestamps=delta_timestamps)
    print(f"LeRobotDataset len={len(dataset)}")

    loader = torch.utils.data.DataLoader(dataset, batch_size=args.batch_size, num_workers=0, shuffle=False)
    batch = next(iter(loader))
    shapes = {
        key: tuple(value.shape) if hasattr(value, "shape") else type(value).__name__ for key, value in batch.items()
    }
    print("batch:", shapes)

    task_transform = openpi_transforms.PromptFromLeRobotTask(meta.tasks)
    repack = openpi_transforms.RepackTransform(
        {
            "observation/exterior_image_1_left": "exterior_image_1_left",
            "observation/wrist_image_left": "wrist_image_left",
            "observation/joint_position": "joint_position",
            "observation/gripper_position": "gripper_position",
            "actions": "actions",
            "prompt": "prompt",
        }
    )
    item = task_transform(dataset[0])
    repacked = repack(item)
    inputs = droid_policy.DroidInputs(model_type=openpi_model.ModelType.PI05)(repacked)
    state = np.asarray(inputs["state"])
    print("DroidInputs state:", state.shape, "prompt:", inputs["prompt"][:60])
    for name, image in inputs["image"].items():
        array = np.asarray(image)
        print(f"DroidInputs image {name}: shape {array.shape} dtype {array.dtype}")
    print("OK: dataset loads, batches, and passes the DROID inputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
