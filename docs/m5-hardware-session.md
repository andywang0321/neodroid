# M5 hardware session — SpaceMouse teleop and recording (`bb8`)

Closes the M5 hardware checklist. Budget ~45–60 min. One person at the arm,
e-stop in reach.

- **S** = `bb8` shell: `ssh andy@10.42.0.1` — the station (`artoo`).
- **C** = client shell (`chopper`): `ssh andy@10.42.0.2`, `cd ~/neodroid` —
  `threepio` + the SpaceMouse. (Any laptop with `threepio` and `pyspacemouse`
  works; the commands are the same.)
- Code: `neodroid` `main` at the commit this file is in.
- Preconditions: arm powered, Desk **FCI** active, e-stop released, Robotiq
  powered, both ZEDs on `bb8`; SpaceMouse plugged into the client; no other
  `artoo` or client running. `~/neodroid/artoo.toml` already has
  `cadence = "client"`; the `[datasets]` defaults (`~/neodroid-datasets`,
  port 9091) apply — no config edit is needed.

If anything moves unexpectedly: hardware e-stop first; the station parks on
disconnect / timeout.

---

## 0. Sync, install, check

### C — client

```bash
cd ~/neodroid
git pull --ff-only
uv sync --group dev
uv pip install --python .venv/bin/python pyspacemouse
.venv/bin/python - <<'PY'
import threepio, pyspacemouse
print("client ok", threepio.__version__)
PY
lsusb | grep -i 3dconnexion || echo "SpaceMouse not found"
.venv/bin/pyspacemouse --list-connected      # after install: the device should appear
```

`pyspacemouse` talks raw HID; if it cannot open the device, check
`ls -l /dev/hidraw*` and give your user access (udev rule / `sudo chmod`).

### S — bb8

```bash
cd ~/neodroid
git pull --ff-only
uv sync --group dev --inexact           # keeps franky / pyzed / pyrobotiqgripper
NEODROID_UV_SYNC_ARGS=--inexact ./scripts/check.sh
.venv/bin/python - <<'PY'
import av, pyarrow, franky, pyzed.sl, pyrobotiqgripper, artoo, threepio
print("station ok", artoo.__version__)
PY
```

`uv sync --group dev --inexact` adds the new recording deps (`pyarrow`,
`av`) without removing the three hardware packages that are installed by
hand. `NEODROID_UV_SYNC_ARGS=--inexact` makes `check.sh` do the same thing.

---

## 1. Start the station, confirm the services

### S — one-time Jacobian convention check (no motion; station stopped)

```bash
cd ~/neodroid
.venv/bin/python scripts/teleop_check.py --ip 172.16.0.2
```

It reads the joint state and compares franky's `zero_jacobian` with a
finite-difference `pose` Jacobian; prints one JSON object and exits 0 only
when the `[linear; angular]` convention agrees. If it fails, stop here — the
teleop IK would push the wrong way. It never commands the arm.

### S — start the station

```bash
cd ~/neodroid
pkill -TERM -f 'artoo --config' 2>/dev/null || true
sleep 1
: > /tmp/artoo-m5.log
.venv/bin/artoo --config artoo.toml >> /tmp/artoo-m5.log 2>&1 &
echo $! > /tmp/artoo-m5.pid
sleep 1; tail -2 /tmp/artoo-m5.log        # expect: listening on ws://0.0.0.0:9090 ...
```

Wait for the hardware warm (~6 s), then check from the client.

### C

```bash
cd ~/neodroid
.venv/bin/python - <<'PY'
from threepio import Robot
with Robot(host="10.42.0.1", port=9090) as robot:
    print("ready:", robot.wait_ready(60))
    print("lifecycle:", robot.spec()["lifecycle"])
    print("recording:", robot.spec()["recording"])
    print("formats:", robot.manifest.recording.formats, "port:", robot.manifest.recording.datasets_port)
    print("modes:", list(robot.manifest.action_modes))
PY
curl -s http://10.42.0.1:9091/datasets; echo
```

Expect `ready`, `formats ('v2.1', 'v3.0')`, `port 9091`, both modes, and
`{"datasets": [...]}`.

---

## 2. Teleop dry run (no new dataset)

### C

```bash
cd ~/neodroid
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090 \
  --tune-port 8765 --tuning ~/.config/neodroid/teleop.json
# then open http://127.0.0.1:8765/ (browser on chopper, or forward the port)
```

The tuning page shows the live device axes and lets you re-map each action
component to a device axis, flip signs, and set deadband and linear/angular
gains — applied on the next tick, no restart. It only edits the client-side
mapping (start/stop/record stay on the keyboard). Without `--tune-port` the
helper is unchanged.

- `space` resets the arm to the reset pose (and, with `--dataset`, starts the
  first episode). Nothing is sent to the station before this first `space`
  (no `step` before the reset); the banner shows the connection, cadence,
  dataset, format and task; the episode index appears on the started/stopped
  lines.
- Nudge the SpaceMouse cap: the arm should follow. **Either button** toggles
  the gripper. The default convention is `ros` (X forward, Y left, Z up,
  roll/pitch/yaw about X/Y/Z); if a direction is reversed, fix it on the
  tuning page or with `--invert x,ry` (then quit and run again).
- `q` quits (a recording in progress is discarded).
- The arm reaches the table if you push far; there is no deadman or
  workspace box — hands on the cap, e-stop in reach.

---

## 3. Smoke: one episode in each format

### C

```bash
cd ~/neodroid

# v3.0 (current lerobot)
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090 \
  --dataset m5-smoke-v3 --task "pick up the red block" --format v3.0

# v2.1 (the pinned openpi consumer)
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090 \
  --dataset m5-smoke-v21 --task "pick up the red block" --format v2.1
```

Keys: `space` start (reset + record_start); `s` stop + success; `f` stop +
failure; `r` redo (discard the episode, reset, start again); `q` quit.

Check the service sees both:

```bash
curl -s http://10.42.0.1:9091/datasets | .venv/bin/python -m json.tool
```

Each dataset should show one episode and its frame count (≈ the number of
steps you sent).

---

## 4. Collect: 2 tasks × 10 episodes (v2.1)

The pinned openpi trainer reads **v2.1**. Two task datasets, one run each:

```bash
# task 1
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090 \
  --dataset pick-block --task "<the exact instruction for task 1>" --format v2.1

# task 2
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090 \
  --dataset pick-tomato --task "<the exact instruction for task 2>" --format v2.1
```

For each episode: `space`, teleoperate, then `s` (success) or `f` (failure);
`r` redoes one you want to throw away. The banner shows the dataset, episode
index and running state. Ten episodes per dataset is the target.

Optional robustness check: while one episode is recording, unplug the Robotiq
USB serial. The episode should finalise as aborted (`success=0`) and the
station should stay up; replug and continue (`reset()` retries). If you do
this, note the episode index.

---

## 5. Download and load a dataset on `chopper`

### C

```bash
curl -s http://10.42.0.1:9091/datasets | .venv/bin/python -m json.tool
mkdir -p ~/datasets
curl -fL -o ~/datasets/pick-block.tar.gz \
  http://10.42.0.1:9091/datasets/pick-block/download
tar -xzf ~/datasets/pick-block.tar.gz -C ~/datasets     # the archive has a top-level pick-block/
ls ~/datasets/pick-block          # meta/ data/ videos/ (meta/neodroid/ sidecar)
```

Load it with the pinned openpi environment (openpi 215abfb, lerobot 0cf8648
= v2.1). This is the "loads and batches" gate — no training:

```bash
cd ~/openpi
# one-time, two-camera patch: drop the missing exterior_image_2_left from the DROID repack
sed -i '/"observation\/exterior_image_2_left": "exterior_image_2_left",/d' src/openpi/training/config.py
.venv/bin/python ~/neodroid/scripts/openpi_droid_check.py \
  ~/datasets/pick-block local/pick-block
```

Expect `dataset local/pick-block: ... episodes ... frames 15 fps`,
`LeRobotDataset len=...`, a `batch` with `actions` shape `(2, 16, 8)` and
images `(2, 3, 720, 1280)` (or whatever the record resolution is), and
`OK: dataset loads, batches, and passes the DROID inputs`.

For the smoke datasets: `... ~/datasets/m5-smoke-v21 local/m5-smoke-v21`.
(v3.0 is not read by the pinned openpi; it is for current lerobot.)

---

## 6. Close out

### C

Quit the helper with `q` (discards any in-progress episode).

### S

```bash
tail -5 /tmp/artoo-m5.log
kill -TERM "$(cat /tmp/artoo-m5.pid)"; wait "$(cat /tmp/artoo-m5.pid)"; echo "exit=$?"
ls -lh ~/neodroid-datasets
```

Record: dataset names, episode counts, any `recording_aborted` / `ik_failure`
warnings, the `artoo` exit code.

---

## If something goes wrong

| symptom | likely cause | fix |
|---|---|---|
| helper: `teleop: could not open a SpaceMouse: ...` | not plugged in, or no HID permission | `lsusb`, `ls -l /dev/hidraw*`; the udev rule in `teleop.md` |
| arm moves the wrong way | axis sign | `--invert x,...` |
| arm does not move but the keyboard works and there is no `ik_failure` warning | UniversalReceiver exposes several HID interfaces; the default one has no axis data | the helper auto-selects the 6-axis interface on Linux; otherwise `--device-index 4` |
| `ik_failure` warnings while pushing | target at joint limit / singular | ease off; the station holds the last target and keeps the session |
| `RecordingError: insufficient_space` | free space < `min_free_gb` | free space on `bb8`, or lower `[datasets] min_free_gb` |
| `RecordingError: format_mismatch` | dataset exists with the other format | use a new dataset name |
| `recording_aborted` in the helper output | a step failed to write / disk dropped below `abort_free_gb` | check `tail /tmp/artoo-m5.log`, free space; the episode is `success=0` |
| load fails on `exterior_image_2_left` | openpi config not patched | the `sed` line in §5 |
| `teleop: hardware_fault: camera ... ZED open failed ...` | station is in `fault`: a camera failed to open during a warm (seen once: the exterior ZED, right after the idle grace closed and re-opened the cameras, `CAMERA MOTION SENSORS NOT DETECTED`) | the helper retries the warm once with a `reset`; if it still fails, check the camera in ZED_Explorer, make sure no other ZED process is running, then run the helper again (or `reset()` from a client). Do not call `wait_ready` first: from `fault` only `reset` triggers the warm. |
| `teleop: the station did not answer within the socket timeout` at startup | a long ZED open (failed re-open, ~13 s) can stall the station during the warm | let it finish; check the station log (`/tmp/artoo-m5.log`); rerun the helper — it will retry the warm from `fault` |
| `ConnectionRefused` on :9091 | dataset service disabled (`port = 0`) | check `[datasets]`; default is 9091 |
| dataset stuck in `curl` list | station died mid-write | check the log; a `.partial` dataset is not listed |
