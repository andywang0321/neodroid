# neodroid

A server/client control package that runs DROID-trained policies on a Franka
Panda station, replacing the deprecated Polymetis controller with `franky`.

- **`artoo`** — the station server. Runs on the robot PC (`bb8`), owns the
  hardware, and speaks the wire protocol. M0 shipped the mock station; M1
  ships the real Franka + ZED station (validated on `bb8`, 2026-12-03).
- **`threepio`** — the client. Ultra-light (numpy + a WebSocket client). The
  user-facing surface is `Robot.reset()` / `Robot.step(action)`.
- **`neodroid-protocol`** — the frozen wire contract (stdlib only).

The design record lives in [`../design/01-architecture.md`](../design/01-architecture.md).
The A/B evidence plan lives in [`../validation/`](../validation/), with the
current runbooks in
[`validation/polymetis_reference/`](../validation/polymetis_reference/).

**Status.** M1 complete: real Franka Panda station through `franky` with two
ZED RGB8 streams, validated on `bb8` (reset, 15 Hz hold/step, timing telemetry,
clean shutdown, unchanged client). M2 is complete: the M2B target-tracking
replay passes (smooth clean; step with one documented target-saturation tick),
with velocity replay kept as a stress test and torque parity unmeasured
([`docs/m2.md`](docs/m2.md)). M3 is complete: the Robotiq gripper backend is in
`artoo`, the neodroid-side π0.5-DROID runner and DROID camera bridge are in the
standalone [`m3_policy`](../m3_policy/README.md) scratch project, and the
operator's pilot showed both stacks succeeding on a block and failing similarly
on a tomato ([`docs/m3.md`](docs/m3.md)). M4 is the always-on station lifecycle:
`artoo` listens before hardware, warms in the background, idles warm, and
recovers from faults ([`docs/m4.md`](docs/m4.md),
[`docs/lifecycle.md`](docs/lifecycle.md)). Recording/teleop and packaging are
later milestones; no recording yet.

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

## Layout

| path | contents |
|---|---|
| `docs/contract.md` | the frozen wire contract (transport, messages, manifest, errors) |
| `docs/m1.md` | M1 scope, hardware facts, design, and acceptance evidence |
| `docs/m2.md` | M2 replay A/B design and the M2B large-amplitude round |
| `docs/m3.md` | M3 scope, result, and M4 handoff |
| `docs/m4.md` | M4 scope, acceptance, and lifecycle decisions |
| `docs/lifecycle.md` | lifecycle state diagram, config, and bb8 checklist |
| `docs/cleanup.md` | post-M3 repo, `bb8`, and `chopper` cleanup |
| `docs/archive/` | completed M0/M2 records and the old three-track M4 draft |
| `packages/neodroid-protocol` | `neodroid_protocol`: types, codec, manifest |
| `packages/neodroid-artoo` | `artoo`: mock and real station backends |
| `packages/neodroid-threepio` | `threepio`: client |
| `tests/` | cross-package architecture tests |
| `scripts/check.sh` | the proving command |

## Conventions

The code follows `agentic-toolkit/agentic-programming-principles.md`:
small files and functions, typed boundaries, pure modules where possible,
expected failures as values, and tests as the specification. The architecture
tests in `tests/test_architecture.py` enforce the file/function budgets and
the package import boundaries.
