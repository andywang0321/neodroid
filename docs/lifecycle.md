# Station lifecycle operator note

This is the operator-facing counterpart to [`docs/m4.md`](m4.md). It describes
the always-on `artoo` process, the `[lifecycle]` configuration, and how to
validate the behaviour on `bb8`. **The software path is implemented; the
hardware table at the end is still to be filled in.**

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
- **WARMING** — one background connect; a client that asks for the station waits
  for this future instead of starting a second connect.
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

## Configuration

Add an optional `[lifecycle]` table to `artoo.toml`. Omitting it uses these
defaults, so existing M1/M3 configurations remain valid.

```toml
[lifecycle]
warm_on_boot = true       # start connecting after the listener is up
idle_grace_s = 300.0      # keep hardware warm this long after a session
connect_timeout_s = 60.0  # bound a client's wait for a warm station
# park_joints = [0.0, -0.628, 0.0, -2.513, 0.0, 1.885, 0.0]  # default: DROID reset pose
```

Unknown keys are rejected by the existing config validator. `park_joints` must
be seven finite joint values inside the Panda limits. `robot.reset_joints`
still controls the pose used by a session `reset()`; `lifecycle.park_joints`
controls the pose held while idle.

## Running

```bash
cd ~/neodroid
.venv/bin/artoo --config artoo.toml
```

The first log line says `listening on ...`; that is printed before the hardware
warm starts. The process stays up if the arm, cameras, or gripper are missing:
the station reports `fault` in `spec` and a client's first `reset` gets a
retryable `hardware_fault`.

Use `.venv/bin/artoo`, not `uv run artoo`: `uv run` re-syncs the venv and drops
the manually installed franky wheel.

## Client use

The v1.0 wire messages and payloads are unchanged, so old client code still
handshakes, resets, and steps once the station is warm. Old clients do not know
the readiness timeout, so a cold first reset can still hit their 5 s socket
timeout; use the current `threepio` for cold starts. It adds:

```python
from threepio import Robot

with Robot(host="10.42.0.1", port=9090, rate=15.0) as robot:
    print(robot.wait_ready(timeout_s=30.0))  # "ready" / "idle" / "active"
    obs = robot.reset()  # waits with readiness_timeout
    obs = robot.step([0.0] * 8)
```

- `Robot(..., readiness_timeout=30.0)` bounds the first `reset` (default 30 s).
- `wait_ready()` polls the additive `spec.lifecycle` block; a station that
  predates it reports `"ready"`. A `fault` state raises `StationError` with the
  fault detail instead of passing the readiness gate.
- The normal request timeout (`timeout`, default 5 s) is unchanged for steps.
- A `hardware_fault` arrives as `threepio.StationError` with
  `code == "hardware_fault"` and `recoverable is True`.

## Expected timings (targets, to be measured on `bb8`)

| event | target | how it is measured |
|---|---|---|
| listener up → port accepts | < 0.5 s | `wait_for_port` / `ss` |
| cold warm (franky + 2 ZED + Robotiq) | ≤ 15 s | first `spec.lifecycle.state == "ready"`; `lifecycle.last_warm_s` |
| warm reconnect inside grace | ≤ 2 s to `reset` return | wall time around `wait_ready` + `reset` |
| idle grace | 300 s default | `last_park_s`, log timestamps |
| idle CPU while warm | to record | `top`/`pidstat` during IDLE |
| close after grace | ≤ 5 s | park/close timestamps |

The manager records `warm_count`, `close_count`, `park_count`, `last_warm_s`,
`last_park_s`, and `last_error` in `spec_response.data.lifecycle`.

## Hardware validation checklist (`bb8`)

Do this after the M1 hardware checks pass. Keep the e-stop available and one
person at the arm. The paste-ready session procedure (helpers, commands,
record table) is [m4-hardware-validation.md](m4-hardware-validation.md).

1. **Cold start, no client** — stop everything, start `.venv/bin/artoo`; confirm
   the listener accepts connections before the hardware is ready; wait for
   `ready`.
2. **Cold client reset** — from `chopper`, `Robot(...).reset()`; record wall
   time and `lifecycle.last_warm_s`; confirm the observation is tick 0 and two
   camera frames arrive.
3. **Warm reconnect** — stop and restart the client within the grace; record
   time to reset; confirm no second hardware connect (`warm_count` unchanged).
4. **Idle close** — wait for the grace; confirm `close_count` increments once,
   cameras are released, and the arm is no longer holding. The `boot` state sits
   between the close and the next client; any client handshake in BOOT starts
   the warm, so the wire evidence is `close_count` 1, the released arm/cameras,
   and the next `spec` showing `warming` (or `ready`).
5. **Second client** — connect two clients; the second must get
   `session_busy` and close.
6. **Fault + retry** — unplug the Robotiq serial (or start with the arm in a
   bad state); confirm the process stays up, the next client gets
   `hardware_fault`, and a later client retries successfully after the bench is
   fixed.
7. **SIGTERM in each state** — send SIGTERM in BOOT, WARMING, READY, ACTIVE,
   and IDLE; exit code 0, hardware released, no orphaned process or camera
   handle.
8. **Soak** — 20 connect → reset → step → disconnect cycles; record
   `warm_count`/`close_count` and check memory/fd growth.
9. **Arm power-cycle** — power-cycle the arm between two clients; confirm the
   next client retries and recovers without restarting `artoo`.
10. **Config compatibility** — start with the old M1/M3 `artoo.toml` (no
    `[lifecycle]`); confirm it serves with the defaults. Then add the table and
    confirm validation rejects unknown/invalid keys.

Record the observed numbers next to the target table; only then update the M4
status from "hardware validation pending".
