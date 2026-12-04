# Hardware deployment on `bb8`

M1 target: a real `artoo` station on `bb8` driving the Panda through `franky`
and the two ZED cameras, behind the unchanged v1.0 wire contract. The client
does not change: the M0 `threepio` quickstart works against this station.

Read [`docs/m1.md`](m1.md) for the design and acceptance numbers. This page is
the machine-side procedure.

---

## 0. What `bb8` already has

- Ubuntu 22.04 real-time kernel and the realtime group (set up for Polymetis).
- The arm in FCI mode at `172.16.0.2`, Desk end-effector load 1.1 kg (CoM
  `[0, 0, 0.057]`). **franky cannot set the load**; it must stay correct in
  Desk. The station config only records it as provenance.
- This station's system version is **4.2.2** (recorded 2026-12-03), i.e.
  libfranka server version **5**. The ZED serials are wrist
  **`14452055`** and exterior **`23474280`**.

## 1. Clone and environment

```bash
git clone https://github.com/andywang0321/neodroid.git ~/neodroid
cd ~/neodroid
uv sync --group dev
```

`uv` is the only package manager for this project. The station is a workspace
member; `neodroid-artoo` requires Python 3.11+ (the uv-managed interpreter is
3.12).

## 2. Install franky for this robot's server version

The default `franky-control` wheel only talks to the newest firmware. Match the
wheel to the robot's **server version** (Desk → system version, then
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

The exact artifact used for verification on the dev machine was
`franky_control-2.1.0+libfranka.0.9.2-cp312-cp312-manylinux_2_34_x86_64.whl`
(sha256 `3127b16027c42c63d61527bbbed57757f5bd5395ac5625ac930fe555cbdc4583`).
Its shipped stubs contain every franky attribute and constructor the arm
backend calls.

`franky-control` is deliberately **not** a project dependency: its correct
wheel depends on the robot's server version, so it is installed into the uv
venv after `uv sync`. Because of that, run the station and the checks with the
venv binaries (`.venv/bin/artoo`, `.venv/bin/python`) rather than `uv run`,
which would sync the venv back to the lock (and remove franky).

If the wheel is wrong, the first connection attempt raises
`IncompatibleVersionException: libfranka: Incompatible library version
(server version: N, library version: M)` — install the wheel for server
version `N`.

## 2b. Install the Robotiq 2F-85 gripper library

The DROID station's gripper is a Robotiq 2F-85 on a USB serial adapter:
`/dev/ttyUSB0`, default Modbus device id **9**. Its Python driver is
`pyrobotiqgripper` v3.x (pure Python: `pymodbus`, `pyserial`, `numpy`). Like
`franky` it is not a project dependency, so install it into the uv venv after
`uv sync`:

```bash
cd ~/neodroid
uv pip install --python .venv/bin/python pyrobotiqgripper
.venv/bin/python -c "import pyrobotiqgripper; print(pyrobotiqgripper.__version__)"
```

Check that `/dev/ttyUSB0` appears when the gripper is plugged in and that the
user can open it:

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

Then use an explicit path; the library otherwise probes every serial port, and
a blanket permission error looks like "no gripper detected". The FTDI adapter
on this station is `0403:6015`; pin a stable symlink so `/dev/ttyUSB0` cannot
move:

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
valid and stable; they are symlinks to the same `/dev/ttyUSB*` inode, so they
do **not** bypass the serial permission checks. The `dialout` group (or a udev
`MODE`/`GROUP` rule) is still what grants access.

and put `com_port = "/dev/robotiq"` in `[gripper]`. The `dialout` group
membership persists across reboots; after `usermod` it applies to new login
sessions (or `newgrp dialout` in the current one). The udev rule keeps the path
and the group/mode stable across replugs.

If the check reports readings that do not track open/close, it now reads fresh
Modbus status after the settle time; the station's normal observation path uses
the cached one-read-per-move value for the 15 Hz loop.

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

Put the wrist and exterior serials into `~/neodroid/artoo.toml` (next step).

## 4. Station configuration

Copy the template from [`docs/m1.md`](m1.md) §Configuration to
`~/neodroid/artoo.toml` and fill in the serials:

```toml
[server]
host = "0.0.0.0"
port = 50051
rate_hz = 15.0
action_timeout_s = 2.0

[robot]
backend = "franky"
ip = "172.16.0.2"
reset_on_start = true
reset_relative_dynamics = 0.1
payload_mass_kg = 1.1
payload_com_m = [0.0, 0.0, 0.057]

[cameras]
"observation/wrist_image_left" = { backend = "zed", serial = 14452055, width = 320, height = 180 }
"observation/exterior_image_1_left" = { backend = "zed", serial = 23474280, width = 320, height = 180 }

[gripper]
backend = "robotiq"          # "null" on a dev machine without a gripper
device_id = 9                # Robotiq Modbus device id
com_port = "/dev/ttyUSB0"    # omit to let the library auto-detect
speed = 150                  # 0..255, higher = faster
force = 100                  # 0..255, higher = grip harder
```

`backend = "null"` keeps the M1 echo behaviour and needs no hardware.

The camera keys must stay the policy keys from contract §4b; the station
builds its manifest from this table.

## 5. Preflight on the real arm

With the e-stop in hand, the workspace clear, FCI active, and no other FCI
client running:

```bash
cd ~/neodroid
.venv/bin/python scripts/hardware_check.py --yes \
  --wrist-serial 14452055 --exterior-serial 23474280
.venv/bin/python scripts/gripper_check.py --yes --device-id 9 --com-port /dev/ttyUSB0
.venv/bin/python scripts/station_smoke.py --config artoo.toml --yes
```

`hardware_check.py` talks to the arm and cameras directly: connect, recover,
DROID collision behaviour, reset, 5 s hold, a ±0.02 rad step, both cameras;
it prints one JSON object.

`gripper_check.py` talks to the Robotiq directly (no arm): connect, `--cycles`
open/close cycles, normalized readings; it prints one JSON object and exits
nonzero if the gripper does not track the commands.

`station_smoke.py` starts the actual `artoo` station from `artoo.toml`, drives
it with the unchanged `threepio` client, and checks the session path: reset,
10 steps, a **second** reset (which switches the motion type again), two live
camera streams, `spec` telemetry, and a clean SIGTERM exit. Both print one
JSON object; exit code 0 only if every `docs/m1.md` bound passes. Run the
station smoke only after the direct check passed.

## 6. Run the station and the client

Station (`bb8`):

```bash
cd ~/neodroid
.venv/bin/artoo --config artoo.toml
```

Client (same machine, or a laptop on the lab network):

```bash
uv add neodroid-threepio            # once published; until then, from the repo
from threepio import Robot

with Robot(host="bb8", port=50051, rate=15.0, timeout=30.0) as robot:
    obs = robot.reset()
    obs = robot.step([0.0] * 8)      # 7 joint velocities + gripper, all zero
    print(obs.keys())
```

The observation dict has the same keys as the M0 mock: `observation/joint_position`,
`observation/joint_velocity`, `observation/gripper_position`,
`observation/wrist_image_left`, `observation/exterior_image_1_left`, diagnostics.

## 7. Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `IncompatibleVersionException` | wrong franky wheel | install the wheel for the robot's server version (§2) |
| `NetworkException: Connection timeout` | wrong IP / FCI off | check `ping 172.16.0.2`, Desk FCI active |
| `RealtimeException` | not a real-time kernel, or no rtprio/memlock | check `uname -a` for PREEMPT_RT and the realtime group; see franky installation docs |
| reflex (`ControlException: ... reflex`) | collision threshold or joint limit | clear in Desk, keep the workspace clear, re-run `hardware_check.py` |
| `ModuleNotFoundError: franky` | wrong environment | `uv pip list \| grep franky`; `uv sync` |
| camera not found / `HardwareFault: camera` | serial wrong, udev, or camera busy | `ZED_Explorer --all`, verify the serials in `artoo.toml`, no other ZED consumer |
| `pyzed` import error | SDK installed for another Python | rerun `.venv/bin/python /usr/local/zed/get_python_api.py` |
| `pyrobotiqgripper is not installed` / gripper connection fault | driver missing, or wrong `com_port` / `device_id` | install per §2b; `ls -l /dev/ttyUSB*`, check the `dialout` group, confirm device id 9 |
| `gripper_check.py` readings do not track open/close | another Modbus client owns the port, the adapter is unplugged, or the command did not settle | close other gripper tools, use the stable `/dev/robotiq` path, rerun the check (it polls fresh status) |
| ZED setup script: `No module named 'requests'` or `No module named pip` | the venv has neither | `uv pip install requests pip`, then rerun the script (2026-12-03 session) |
| station refuses to start with a config problem | invalid TOML | the CLI prints every problem; fix `artoo.toml` |
| client disconnects during the first reset | the reset move blocks longer than the client timeout | `Robot(..., timeout=30)`; the station's ping timeout is 60 s by design |
| reset is very slow | `robot.reset_relative_dynamics` too small | it is an absolute fraction (the robot dynamics layer is pinned to 1.0); raise it toward 0.25 in `artoo.toml` |
| port already in use | stale station | `pkill -f 'uv run artoo'` (never run two stations) |

Only one client and one FCI owner at a time. Do not run Polymetis and the
station together.
