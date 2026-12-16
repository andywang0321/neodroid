# Station lifecycle (operator note)

`artoo` is an always-on station. It listens before it opens any hardware,
warms in the background, keeps the hardware warm across client sessions, and
releases it after an idle grace. A fault is a retryable station state, never a
process exit. This note describes the states, the `[lifecycle]` configuration,
client behaviour, and what the station does on `bb8`.

## State diagram

```text
                 warm_on_boot=true
BOOT ────────────────► WARMING ──ok──► READY
  ▲                       │               │
  │                       └──fault──► FAULT
  │                                       │
  │  next client                          │ client hello + reset
  │                                       ▼
  │                                     ACTIVE
  │                                       │
  │                                  release(faulted=false)
  │                                       ▼
  │                                     IDLE ──grace expires──► CLOSING ──► BOOT
  │                                       │
  │                                  client reset
  │                                       ▼
  └──────────────────────────────────── ACTIVE

FAULT ──next client──► WARMING (retry)
```

- **BOOT** — listener up, no hardware open.
- **WARMING** — one background connect; a client that asks for the station
  waits for this future instead of starting a second connect.
- **READY** — hardware warm, no client; an idle timer is running if no client
  has reserved the slot.
- **ACTIVE** — one client owns the station. A second connection receives
  `session_busy`.
- **IDLE** — after a session: arm parked, cameras paused, hardware warm, grace
  timer running. A reconnect inside the grace skips hardware connect.
- **FAULT** — connect/park/session hardware failure; hardware is closed. The
  next client retries WARMING.
- **CLOSING** — hardware release in progress; new clients are refused for the
  short transition.

The manager records `warm_count`, `close_count`, `park_count`, `last_warm_s`,
`last_park_s`, and `last_error` in `spec_response.data.lifecycle`.

## Configuration

Add an optional `[lifecycle]` table to `artoo.toml`. Omitting it uses these
defaults.

```toml
[lifecycle]
warm_on_boot = true       # start connecting after the listener is up
idle_grace_s = 300.0      # keep hardware warm this long after a session
connect_timeout_s = 60.0  # bound a client's wait for a warm station
# park_joints = [0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0]  # default: DROID reset pose
```

Unknown keys are rejected by the config validator. `park_joints` must be seven
finite joint values inside the Panda limits. `robot.reset_joints` controls the
pose used by a session `reset()`; `lifecycle.park_joints` controls the pose
held while idle.

## Running

```bash
cd ~/neodroid
.venv/bin/artoo --config artoo.toml
```

The first log line says `listening on ...`; it is printed before the hardware
warm starts. The process stays up if the arm, cameras, or gripper are missing:
the station reports `fault` in `spec` and a client's first `reset` gets a
retryable `hardware_fault`.

Use `.venv/bin/artoo`, not `uv run artoo`: `uv run` re-syncs the venv and
drops the manually installed franky wheel.

## Client use

The v1.0 wire messages and payloads are unchanged; a v1.0 client still
handshakes, resets, and steps once the station is warm. A v1.0 client has no
readiness timeout, so a cold first reset can still hit its 5 s socket timeout;
use the current `threepio` for cold starts. Its additions:

```python
from threepio import Robot

with Robot(host="10.42.0.1", port=9090, rate=15.0) as robot:
    print(robot.wait_ready(timeout_s=30.0))  # "ready" / "idle" / "active"
    obs = robot.reset()  # waits with readiness_timeout
    obs = robot.step([0.0] * 8)
```

- `Robot(..., readiness_timeout=30.0)` bounds the first `reset` (default 30 s).
- `wait_ready()` polls the additive `spec.lifecycle` block. A `fault` state
  raises `StationError` with the fault detail instead of passing the readiness
  gate.
- The normal request timeout (`timeout`, default 5 s) is unchanged for steps.
- A `hardware_fault` arrives as `threepio.StationError` with
  `code == "hardware_fault"` and `recoverable is True`.

## Expected timings

Measured on `bb8` (Panda + two ZEDs + Robotiq 2F-85, franky server-version-5
wheel); the validation transcript is in the archive.

| event | expected |
|---|---|
| listener up → port accepts | ~150 ms |
| cold warm (franky + two ZEDs + Robotiq) | 5.4–8.6 s (`last_warm_s`; 5.95 s typical) |
| cold reset | ~0.35 s; tick 0; two `(180, 320, 3)` images |
| warm reconnect inside grace | `wait_ready` immediate (`idle`); reset ~0.36 s; `warm_count` unchanged |
| idle close after grace | `close_count` 1; FCI/USB released; next `spec` shows `warming` or `ready` |
| idle CPU while warm | ~0 % |
| 20-cycle soak | 15–21 s per run; `warm_count` unchanged; `close_count` 0 on a fresh run; RSS +~1 MB, fds unchanged |

`warm_count` increments once per hardware connect, `close_count` once per
release, `park_count` once per idle park. In the soak the `park_count` value
read immediately after the last cycle can be one short while the last park is
in flight; it settles on the next read.

## Operational notes

- **BOOT is not wire-readable.** Any client handshake in BOOT starts the warm,
  so the first post-grace `spec` shows `warming` (or `ready`). The idle-close
  evidence is `close_count` 1, the released arm and cameras checked on `bb8`
  before connecting, and the next `spec` showing the new warm.
- **A spec-only client followed immediately by another client** can transiently
  get `session_busy`: the close/release is asynchronous. Retry after a second.
- **A `spec` sent right after a `hardware_fault`** can briefly read `active`
  while the manager finishes the fault; `last_error` is already set and a
  second later the state is `fault`.
- **After a soak**, an immediate `spec` can show `active` and a `park_count`
  one short while the last park is in flight. Sleep a second before reading.
- **FCI vs arm web:** `ss -tn | grep 172.16.0.2` matches the arm's web port
  (443). The FCI control link is `172.16.0.2:1337`; use `:1337` for the
  arm-release check.
- **After an arm power-cycle**, the first motion can hit a libfranka reflex
  (`joint_motion_generator_acceleration_discontinuity` on the reset/park
  `move_to`, likely the joint lock/unlock transient). The station reports a
  retryable `hardware_fault`, stays up, and the next `reset()` retries. If it
  recurs, inspect the reset/park motion and the arm's joint state.
