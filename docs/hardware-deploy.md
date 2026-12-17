# Hardware deployment on `bb8`

Install, configure, and run the real `artoo` station on `bb8`. The station
drives a Franka Emika Panda through `franky`, two ZED cameras and a Robotiq
2F-85 gripper, behind the v1.0 wire contract. The client does not need any
hardware SDKs. The system design is in [`architecture.md`](architecture.md);
the always-on lifecycle is in [`lifecycle.md`](lifecycle.md).

---

## 0. What `bb8` has

- Ubuntu 22.04 with the real-time kernel and the realtime group.
- Franka Emika Panda in FCI mode at `172.16.0.2`. Desk end-effector load
  **1.1 kg**, CoM `[0, 0, 0.057]`. franky cannot set the load: it must stay
  correct in Desk (the station config records it as provenance).
- Robot system **4.2.2** → libfranka **server version 5**.
- ZED SDK 5.4.1; wrist ZED-M serial **`14452055`**, exterior ZED 2 serial
  **`23474280`**.
- Robotiq 2F-85 on a USB serial adapter (FTDI `0403:6015`), Modbus device id 9.
- `uv` is the only package manager for this project.

## 1. Clone and environment

```bash
git clone https://github.com/andywang0321/neodroid.git ~/neodroid
cd ~/neodroid
uv sync --group dev
```

`artoo` requires Python 3.11+ (the uv-managed interpreter is 3.12). `franky`,
`pyrobotiqgripper` and the ZED Python API are **not** project dependencies —
they depend on the robot's firmware and the host SDK — so they are installed
into the uv venv after `uv sync`, as below. Because `uv run` re-syncs the venv
and would remove them, run the station and the checks with the venv binaries
(`.venv/bin/artoo`, `.venv/bin/python`).

## 2. Install franky for this robot's server version

The default `franky-control` wheel talks only to the newest firmware. Match
the wheel to the robot's **server version** (Desk → system version, then
<https://frankarobotics.github.io/docs/compatibility.html>):

| robot system | server version | index suffix | bundled libfranka |
|---|---|---|---|
| ≥ 4.2.1 | 5 | `by-robot-server-version/5/` | 0.9.2 (server-5 rebuild of the 0.9 line) |
| ≥ 4.0.0 | 4 | `by-robot-server-version/4/` | 0.8.0 |

```bash
cd ~/neodroid
uv pip install "franky-control==2.1.0+libfranka.0.9.2" \
  --extra-index-url "https://timschneider42.github.io/franky/whl/by-robot-server-version/5/"
uv pip list | grep franky        # must end in +libfranka.0.9.2
```

This station's wheel is
`franky_control-2.1.0+libfranka.0.9.2-cp312-cp312-manylinux_2_34_x86_64.whl`
(sha256 `3127b16027c42c63d61527bbbed57757f5bd5395ac5625ac930fe555cbdc4583`).

If the wheel is wrong, the first connection raises
`IncompatibleVersionException: libfranka: Incompatible library version
(server version: N, library version: M)` — install the wheel for server
version `N`.

## 2b. Install the Robotiq 2F-85 gripper library

The gripper driver is `pyrobotiqgripper` v3.x (pure Python: `pymodbus`,
`pyserial`, `numpy`). Install it into the uv venv:

```bash
cd ~/neodroid
uv pip install --python .venv/bin/python pyrobotiqgripper
.venv/bin/python -c "import pyrobotiqgripper; print(pyrobotiqgripper.__version__)"
```

Check that the USB adapter appears and that the user can open it:

```bash
id -nG | tr ' ' '\n' | grep -x dialout
ls -l /dev/ttyUSB0
# expected: crw-rw---- 1 root dialout ...
```

If `dialout` is missing, add it once and start a new login session (or
`newgrp dialout` for the current shell):

```bash
sudo usermod -aG dialout "$USER"
```

Use an explicit path; the library otherwise probes every serial port, and a
permission error looks like "no gripper detected". Pin a stable symlink so
`/dev/ttyUSB0` cannot move:

```bash
sudo tee /etc/udev/rules.d/99-robotiq.rules <<'EOF'
SUBSYSTEM=="tty", ATTRS{idVendor}=="0403", ATTRS{idProduct}=="6015", SYMLINK+="robotiq", GROUP="dialout", MODE="0660"
EOF
sudo udevadm control --reload-rules
sudo udevadm trigger
ls -l /dev/robotiq
```

Then use `/dev/robotiq` everywhere:

```bash
# preferred: read the exact [gripper] settings from artoo.toml
.venv/bin/python scripts/gripper_check.py --yes --config artoo.toml

# or override the path explicitly
.venv/bin/python scripts/gripper_check.py --yes --com-port /dev/robotiq --device-id 9
```

The `/dev/serial/by-id/...` and `/dev/serial/by-path/...` links are equally
valid; they are symlinks to the same inode and do not bypass the serial
permission checks. The `dialout` group (or the udev `MODE`/`GROUP` rule) is
what grants access.

## 3. Install the ZED SDK and its Python bindings

1. Download the ZED SDK for Ubuntu 22.04 (CUDA) from
   <https://www.stereolabs.com/developers/release> and install it
   (`chmod +x ZED_SDK_*.run && ./ZED_SDK_*.run`, reboot if the installer asks).
2. Install the Python API into the uv environment, not the system Python:

```bash
cd ~/neodroid
uv sync --group dev                    # creates .venv and installs the workspace
uv pip install requests pip            # the ZED setup script needs both in the venv
.venv/bin/python /usr/local/zed/get_python_api.py
rm -f pyzed-*.whl                      # the SDK script downloads the wheel into the cwd
.venv/bin/python -c "import pyzed.sl as sl; print(sl.Camera.get_sdk_version())"
```

3. List the camera serials:

```bash
/usr/local/zed/tools/ZED_Explorer --all   # or run ZED_Explorer with no args
```

Put the wrist and exterior serials into `artoo.toml` (next step).

## 4. Station configuration

Copy this template to `~/neodroid/artoo.toml` and fill in the serials.

```toml
[server]
host = "0.0.0.0"
port = 50051
rate_hz = 15.0
action_timeout_s = 2.0
cadence = "clock"            # "clock" (fixed grid) or "client" (client-paced)

[robot]
backend = "franky"
ip = "172.16.0.2"
reset_on_start = true
reset_relative_dynamics = 0.1
payload_mass_kg = 1.1        # provenance only; Desk's value is what matters
payload_com_m = [0.0, 0.0, 0.057]
# reset_joints = [0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0]

[lifecycle]
warm_on_boot = true
idle_grace_s = 300.0
connect_timeout_s = 60.0
# park_joints = [0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0]   # default: DROID reset pose

[cameras]
"observation/wrist_image_left" = { backend = "zed", serial = 14452055, width = 320, height = 180, record_width = 1280, record_height = 720 }
"observation/exterior_image_1_left" = { backend = "zed", serial = 23474280, width = 320, height = 180, record_width = 1280, record_height = 720 }

[gripper]
backend = "robotiq"          # "null" on a dev machine without a gripper
device_id = 9                # Robotiq Modbus device id
com_port = "/dev/robotiq"    # omit to let the library auto-detect
speed = 150                  # 0..255, higher = faster
force = 100                  # 0..255, higher = grip harder

[datasets]
root = "~/neodroid-datasets"  # where recorded datasets live
host = "0.0.0.0"              # dataset HTTP service bind address
port = 9091                   # 0 disables the service
min_free_gb = 10.0            # refuse record_start below this free space
abort_free_gb = 2.0           # abort a recording if free space drops below this
```

`backend = "fake"` for the arm, `"fake"` cameras and the `"null"` gripper make
the station run without hardware (see `examples/artoo.fake.toml`). The camera
keys are policy keys; the manifest is built from this table. Unknown keys are
rejected with a clear message. The `[lifecycle]` and `[datasets]` tables are
optional (defaults above); `record_width`/`record_height` default to
1280×720.

## 5. Preflight on the real arm

With the e-stop in hand, the workspace clear, FCI active, and no other FCI
client running:

```bash
cd ~/neodroid
.venv/bin/python scripts/hardware_check.py --yes \
  --wrist-serial 14452055 --exterior-serial 23474280
.venv/bin/python scripts/gripper_check.py --yes --device-id 9 --com-port /dev/robotiq
.venv/bin/python scripts/station_smoke.py --config artoo.toml --yes
```

`hardware_check.py` talks to the arm and cameras directly: connect, recover,
DROID collision behaviour, reset, 5 s hold, a ±0.02 rad step, both cameras; it
prints one JSON object.

`gripper_check.py` talks to the Robotiq directly (no arm): connect, open/close
cycles, normalized readings; it prints one JSON object and exits nonzero if the
gripper does not track commands.

`station_smoke.py` starts the actual `artoo` station from `artoo.toml`, drives
it with the unchanged `threepio` client, and checks the session path: reset, 10
steps, a second reset (which switches motion type again), two live camera
streams, `spec` telemetry, and a clean SIGTERM exit. Both print one JSON object;
exit code 0 only if every bound passes. Run the station smoke only after the
direct check passed.

## 6. Run the station and the client

Station (`bb8`):

```bash
cd ~/neodroid
.venv/bin/artoo --config artoo.toml
```

Client (same machine, or a laptop on the lab network):

```bash
uv add neodroid-threepio            # once published; until then, from the repo
```

```python
from threepio import Robot

with Robot(host="bb8", port=50051, rate=15.0, timeout=30.0) as robot:
    obs = robot.reset()
    obs = robot.step([0.0] * 8)  # 7 joint velocities + gripper, all zero
    print(obs.keys())
```

The observation dict has `observation/joint_position`,
`observation/joint_velocity`, `observation/gripper_position`,
`observation/joint_target`, `observation/wrist_image_left`,
`observation/exterior_image_1_left`, and the `neodroid/*` diagnostics.
`robot.wait_ready()` and `readiness_timeout` cover a cold first reset; see
[`lifecycle.md`](lifecycle.md).

## 7. Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `IncompatibleVersionException` | wrong franky wheel | install the wheel for the robot's server version (§2) |
| `NetworkException: Connection timeout` | wrong IP / FCI off | check `ping 172.16.0.2`, Desk FCI active |
| `RealtimeException` | not a real-time kernel, or no rtprio/memlock | check `uname -a` for PREEMPT_RT and the realtime group |
| reflex (`ControlException: ... reflex`) | collision threshold or joint limit | clear in Desk, keep the workspace clear, re-run `hardware_check.py` |
| `ModuleNotFoundError: franky` | wrong environment | `uv pip list \| grep franky`; load with `.venv/bin/artoo` |
| camera not found / `HardwareFault: camera` | serial wrong, udev, or camera busy | `ZED_Explorer --all`, verify the serials, no other ZED consumer |
| `pyzed` import error | SDK installed for another Python | rerun `.venv/bin/python /usr/local/zed/get_python_api.py` |
| `pyrobotiqgripper is not installed` / gripper connection fault | driver missing, or wrong `com_port` / `device_id` | install per §2b; check `dialout`, confirm device id 9 |
| `gripper_check.py` readings do not track open/close | another Modbus client owns the port, the adapter is unplugged, or the command did not settle | close other gripper tools, use `/dev/robotiq`, rerun the check (it polls fresh status) |
| ZED setup script: `No module named 'requests'` or `No module named pip` | the venv has neither | `uv pip install requests pip`, then rerun the script |
| station refuses to start with a config problem | invalid TOML | the CLI prints every problem; fix `artoo.toml` |
| client disconnects during the first reset | the reset move blocks longer than the client timeout | `Robot(..., timeout=30)`; or call `wait_ready()` first |
| reset is very slow | `robot.reset_relative_dynamics` too small | it is an absolute fraction; raise it toward 0.25 |
| port already in use | stale station | `pkill -f 'artoo --config'` (never run two stations) |
| first motion after an arm power-cycle hits a reflex | libfranka acceleration discontinuity (joint lock/unlock transient) | retry: the station is in retryable `hardware_fault`; the next `reset()` recovers |
| client gets `session_busy` right after a spec-only client | the previous session's release is still finishing | retry after a second |

Only one client and one FCI owner at a time. Do not run Polymetis and the
station together.
