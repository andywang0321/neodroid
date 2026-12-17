# Recording datasets

`artoo` records episodes **server-side** into LeRobot datasets. Recording is
opt-in, per episode, and lives next to the control session: the client asks
for it over the same WebSocket, the station captures the 720p frames, the
state and the applied actions, and writes the dataset.

## Quick start

```python
from threepio import Robot

with Robot(host="bb8", port=50051, rate=15.0) as robot:
    robot.reset()                                   # after this a recording can start
    robot.start_recording("pick-block", task="pick up the block", format="v3.0")
    obs = robot.reset()
    for _ in range(150):
        obs = robot.step(action, action_mode="joint_velocity")   # or cartesian_velocity
    info = robot.stop_recording(success=True)       # {"dataset": ..., "episode_index": ..., "frames": 150, ...}
```

- `start_recording(dataset, task, format)` must come after a `reset`.
  It creates the dataset on first use; later calls append episodes.
- `stop_recording(success=True | False)` commits the episode. `success` is the
  only outcome label; post-hoc labelling is the user's own business.
- `discard_recording()` drops the in-progress episode (the “redo” path) and
  leaves the dataset as it was.
- A `reset` / fault / `action_timeout` / disconnect while recording finalises
  the episode as aborted (`success = 0.0`).
- `with robot.recording(dataset, task, format=...) as rec:` is the same thing
  as a context manager: on exit it stops (success=False) unless you already
  called `rec.stop(success=...)` or `rec.discard()`.
- `robot.spec()["recording"]` is `{"active", "dataset", "format"}`.

Episodes are `(observation, action)` pairs at the control rate (15 Hz):

```
reset() ──► record_start ──► step a0 ──► step a1 ──► … ──► record_stop
             pending obs_0        frame (obs_0, a0) …
```

`record_start` captures a fresh pending observation; each recorded step pairs
the pending observation with the action it applies; the returned observation
becomes the next pending observation; `record_stop` drops the trailing
observation. The reset motion is not part of an episode. A hold step
(`action: null`) is recorded as the zero joint-velocity action with the
measured gripper position.

## Dataset formats

`format` is chosen when a dataset is created and is fixed for its lifetime:
re-opening a dataset with another format is a `format_mismatch` recording
error. Both formats are first-class; the station writes the files itself
(pyarrow + PyAV), so `lerobot` and `torch` are not station dependencies.

| format | consumer | layout |
|---|---|---|
| `"v2.1"` | openpi at `215abfb` (lerobot `0cf8648`, `CODEBASE_VERSION` v2.1) | `meta/info.json`, `meta/stats.json`, `meta/tasks.jsonl`, `meta/episodes.jsonl`, `meta/episodes_stats.jsonl`, `data/chunk-000/episode_000000.parquet`, `videos/chunk-000/<key>/episode_000000.mp4` |
| `"v3.0"` | current lerobot (0.7.1, `CODEBASE_VERSION` v3.0) | `meta/info.json`, `meta/stats.json`, `meta/tasks.parquet`, `meta/episodes/chunk-000/file-000.parquet`, `data/chunk-000/file-000.parquet`, `videos/chunk-000/<key>/file-000.mp4` |

One episode is written per shard file (`file-<episode_index>`) in v3.0; the
episode metadata carries the chunk/file indices and timestamps. Episodes
append across sessions in both formats (a new episode reopens the dataset and
continues the counters and stats).

## What is recorded

Feature names follow openpi's DROID LeRobot converter (there is no
`observation.` prefix):

| feature | dtype | shape | notes |
|---|---|---|---|
| `exterior_image_1_left` | video | (720, 1280, 3) | H.264, one frame per tick |
| `wrist_image_left` | video | (720, 1280, 3) | H.264 |
| `joint_position` | float32 | (7,) | measured at capture, rad |
| `joint_velocity` | float32 | (7,) | measured, rad/s |
| `gripper_position` | float32 | (1,) | 0 = open, 1 = closed |
| `actions` | float32 | (8,) | the canonical joint-velocity action |
| `success` | float32 | (1,) | 1.0 / 0.0, constant per episode |

Plus the LeRobot standard columns (`timestamp` = frame_index / fps,
`frame_index`, `episode_index`, `index`, `task_index`) and the task string in
the tasks table. `fps` is `rate_hz` (15.0).

`actions` is **always the canonical joint-velocity 8-vector**, whatever
`action_mode` the step arrived in: in `cartesian_velocity` mode the station's
IK turns the twist into a joint target `q_d`, and `(q_d - q) / 0.2` is that
action. Joint velocity is the information-complete form (`q̇ → J q̇` is
deterministic; the reverse loses the nullspace) and it is DROID's action
space. A dataset therefore has one action space even if a session mixes
modes.

The two cameras are recorded at `record_width × record_height` from the
camera config (default 1280×720); the policy stream stays 320×180. `[datasets]
root` holds the dataset directories; `meta/neodroid/` is a sidecar outside the
LeRobot tables:

- `meta/neodroid/provenance.json` (dataset-level: created_at, formats, fps,
  record resolution, camera keys/serials, artoo/neuron version, config hash);
- `meta/neodroid/episode-<index>.json` (per episode: task, success, frames,
  provenance, and per-frame: tick, `t_capture_ns`, `t_apply_ns`, warnings,
  incoming `action_mode`, raw action, `joint_target`).

The sidecar's per-frame `action_mode` + raw action give an intervention mask
for mixed-mode (e.g. DAgger) episodes.

## Configuration and disk guard

```toml
[datasets]
root = "~/neodroid-datasets"
host = "0.0.0.0"
port = 9091
min_free_gb = 10.0     # record_start is refused below this
abort_free_gb = 2.0    # an episode is aborted below this
```

`port = 0` disables the dataset HTTP service. A mid-episode space failure
aborts the episode (`success = 0`) and adds the warning `recording_aborted` to
the observation; the session stays usable.

## Dataset service and client helpers

The station's HTTP service (default `:9091`, on the same host) serves the
dataset directories; dataset bytes never cross the control WebSocket.

- `GET /datasets` → `{"datasets": [{"name", "format", "episodes", "frames", "tasks", "size_bytes"}]}`
- `GET /datasets/<name>/download` → tar.gz of the dataset directory
- `DELETE /datasets/<name>` → `{"deleted": "<name>"}`

From the client:

```python
robot.datasets()                              # list of dicts
robot.download_dataset("pick-block", "pick-block.tar.gz")   # writes the archive
robot.delete_dataset("pick-block")            # removes it from the station
```

`download_dataset(name, dest)` writes the tar.gz to `dest`; extract it where
the training consumer expects the dataset. The port comes from
`manifest.recording.datasets_port`.

## Loading with openpi's DROID fine-tune

The pinned openpi (`215abfb`) consumes LeRobot v2.1. Its
`LeRobotDROIDDataConfig` repacks `exterior_image_1_left`,
`exterior_image_2_left`, `wrist_image_left`, `joint_position`,
`gripper_position`, `actions`, `prompt`. The station has **two** cameras, so
patch the repack mapping in `src/openpi/training/config.py` — remove the
`"observation/exterior_image_2_left": "exterior_image_2_left"` line from
`LeRobotDROIDDataConfig.create`. `DroidInputs` itself uses only
`exterior_image_1_left` and `wrist_image_left` (the third view is a masked
zero image), so the model path is unchanged. No placeholder video is recorded.

openpi resolves a dataset by `repo_id` under `HF_LEROBOT_HOME` (default
`~/.cache/huggingface/lerobot/<org>/<name>`) or on the Hub; extract the
downloaded archive to e.g. `~/.cache/huggingface/lerobot/local/pick-block`
and set `repo_id="local/pick-block"` in `pi05_droid_finetune`.

For the v2.1 format the recorder's load-back test is the pinned lerobot
(`0cf8648`); for v3.0 it is current lerobot (0.7.1). Tests: see
`packages/neodroid-artoo/tests/`.
