# neodroid

A server/client control package that runs DROID-trained policies on a Franka
Panda station, replacing the deprecated Polymetis controller with `franky`.

- **`artoo`** — the station server. Runs on the robot PC (`bb8`), owns the
  arm, the two ZED cameras and the Robotiq 2F-85, and serves one client at a
  time.
- **`threepio`** — the client. Ultra-light (numpy + a WebSocket client). The
  user-facing surface is `Robot.reset()` / `Robot.step(action)`.
- **`neodroid-protocol`** — the wire contract (stdlib only).

The station is real and hardware-validated on `bb8`: DROID's impedance control
law, the 15 Hz policy loop, and an always-on lifecycle that warms, parks and
recovers without restarting the process. **M5 adds dataset recording and
SpaceMouse teleoperation** — see [`docs/m5.md`](docs/m5.md) and the
hardware-session runbook [`docs/m5-hardware-session.md`](docs/m5-hardware-session.md).

## Install

| you are | run | get |
|---|---|---|
| writing a policy | `uv add neodroid-threepio` (or `pip install neodroid-threepio`) | `threepio` + numpy + a WebSocket client; **no** station, `websockets`, `torch`, or `franky` |
| running a station | clone the repo on `bb8` and follow [`docs/hardware-deploy.md`](docs/hardware-deploy.md); `neodroid-artoo` is not published to PyPI | the station with its pinned franky/ZED stack |
| developing this repo | `uv sync --group dev` | all workspace members + dev tools |

Do **not** `uv add neodroid`: that name on PyPI is an unrelated project
(SINTEF's NeoDroid). The repo root is a virtual workspace and is not
installable. See [`docs/packaging.md`](docs/packaging.md) for the policy and
release checklist.

## Quickstart

```bash
uv sync --group dev
./scripts/check.sh

# terminal 1: mock station
uv run artoo-mock --port 9090

# terminal 2: client
uv run python - <<'PY'
from threepio import Robot
with Robot(host="127.0.0.1", rate=15.0) as robot:
    obs = robot.reset()
    for _ in range(20):
        obs = robot.step([0.0] * 8)
    print(obs["observation/joint_position"].shape, robot.control_rate)
PY
```

## Docs

| path | contents |
|---|---|
| [`docs/architecture.md`](docs/architecture.md) | the system: controller, action semantics, observations, timing, lifecycle, safety |
| [`docs/contract.md`](docs/contract.md) | the wire contract: transport, messages, manifest, errors |
| [`docs/lifecycle.md`](docs/lifecycle.md) | the always-on station: states, configuration, expected timings |
| [`docs/hardware-deploy.md`](docs/hardware-deploy.md) | `bb8` installation, preflight, run, troubleshooting |
| [`docs/recording.md`](docs/recording.md) | datasets: recording API, formats, what is recorded, the dataset service |
| [`docs/teleop.md`](docs/teleop.md) | the SpaceMouse teleop helper and its keys |
| [`docs/m5.md`](docs/m5.md) | M5 scope, decisions and acceptance |
| [`docs/m5-hardware-session.md`](docs/m5-hardware-session.md) | the M5 hardware-session runbook |
| [`docs/packaging.md`](docs/packaging.md) | distributions, versioning, release checklist |
| [`../design/`](../design/) | current design notes (M5) |

Completed-milestone records and validation evidence live in the workspace
archive, outside this repository: `../archive/`.

## Layout

| path | contents |
|---|---|
| `packages/neodroid-protocol` | `neodroid_protocol`: types, codec, manifest |
| `packages/neodroid-artoo` | `artoo`: station, hardware backends, lifecycle server, mock |
| `packages/neodroid-threepio` | `threepio`: the client |
| `tests/` | cross-package architecture tests |
| `scripts/` | `check.sh`, station smoke and hardware checks, the openpi DROID load check |
| `examples/` | the SpaceMouse teleop helper (`teleop.py`), fake station config |
| `docs/` | architecture, contract, operator notes |

## Conventions

The code follows `agentic-toolkit/agentic-programming-principles.md`:
small files and functions, typed boundaries, pure modules where possible,
expected failures as values, and tests as the specification. The architecture
tests in `tests/test_architecture.py` enforce the file/function budgets and
the package import boundaries.
