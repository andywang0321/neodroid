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
| ≥ 4.2.1 | 5 | `by-robot-server-version/5/` | 0.9.1 (DROID's era) |
| ≥ 4.0.0 | 4 | `by-robot-server-version/4/` | 0.8.0 |

```bash
cd ~/neodroid
uv pip install "franky-control==2.1.0" \
  --extra-index-url "https://timschneider42.github.io/franky/whl/by-robot-server-version/5/"
uv pip list | grep franky        # must end in +libfranka.0.9.1
```

If the wheel is wrong, the first connection attempt raises
`IncompatibleVersionException: libfranka: Incompatible library version
(server version: N, library version: M)` — install the wheel for server
version `N`.

## 3. Install the ZED SDK and its Python bindings

1. Download the ZED SDK for Ubuntu 22.04 (CUDA) from
   <https://www.stereolabs.com/developers/release> and install it
   (`chmod +x ZED_SDK_*.run && ./ZED_SDK_*.run`, reboot if the installer asks).
2. Install the Python API into the uv environment, not the system Python:

```bash
cd ~/neodroid
uv run python /usr/local/zed/get_python_api.py
uv run python -c "import pyzed.sl as sl; print(sl.Camera.get_sdk_version())"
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
"observation/wrist_image_left" = { backend = "zed", serial = 0, width = 320, height = 180 }
"observation/exterior_image_1_left" = { backend = "zed", serial = 0, width = 320, height = 180 }
```

The camera keys must stay the policy keys from contract §4b; the station
builds its manifest from this table.

## 5. Preflight on the real arm

With the e-stop in hand, the workspace clear, FCI active, and no other FCI
client running:

```bash
cd ~/neodroid
uv run python scripts/hardware_check.py --yes \
  --wrist-serial <wrist> --exterior-serial <exterior>
```

It connects, recovers, sets DROID's collision behaviour, resets to the DROID
pose, holds 5 s at 15 Hz, performs a ±0.02 rad step on joint 1, opens both
cameras, and prints one JSON object. Exit code 0 only if every bound in
`docs/m1.md` §Acceptance passes.

## 6. Run the station and the client

Station (`bb8`):

```bash
cd ~/neodroid
uv run artoo --config artoo.toml
```

Client (same machine, or a laptop on the lab network):

```bash
uv add neodroid-threepio            # once published; until then, from the repo
from threepio import Robot

with Robot(host="bb8", port=50051, rate=15.0) as robot:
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
| `pyzed` import error | SDK installed for another Python | rerun `uv run python /usr/local/zed/get_python_api.py` |
| station refuses to start with a config problem | invalid TOML | the CLI prints every problem; fix `artoo.toml` |
| port already in use | stale station | `pkill -f 'uv run artoo'` (never run two stations) |

Only one client and one FCI owner at a time. Do not run Polymetis and the
station together.
