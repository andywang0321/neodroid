# Station lifecycle operator note

This is the operator-facing counterpart to [`docs/m4.md`](m4.md). It describes
the always-on `artoo` process, the `[lifecycle]` configuration, and how to
validate the behaviour on `bb8`. **Software implemented; hardware validated on
`bb8` on 2026-12-16 (results below; raw transcript `validation/m4-logs.txt`).**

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

## Timings and measured results (`bb8`, 2026-12-16)

Targets from the design; measured values from the 2026-12-16 hardware validation
(raw transcript `validation/m4-logs.txt` in the workspace; procedure
[m4-hardware-validation.md](m4-hardware-validation.md)).

| event | target | measured 2026-12-16 |
|---|---|---|
| listener up → port accepts | < 0.5 s | **152 ms** |
| cold warm (franky + 2 ZED + Robotiq) | ≤ 15 s | **5.95 s** (`last_warm_s`; other warms 5.4–8.6 s) |
| cold reset | — | 0.35 s; tick 0; two `(180, 320, 3)` images |
| warm reconnect inside grace | ≤ 2 s to `reset` return | `wait_ready` 0.00 s (`idle`); reset **0.36 s**; `warm_count` unchanged |
| idle grace | 300 s default; 10 s in the test | `close_count` 1; FCI/USB released; next spec `warming`; `warm_count` 1 |
| idle CPU while warm | record | **0.0 %** (`top` snapshot, idle); the post-soak 13.3 % snapshot was taken immediately after the last cycle and is not an idle sample |
| close after grace | ≤ 5 s | observed at grace + 3 s: `close_count` 1, next spec `warming` (a client in BOOT starts the warm) |
| 20-cycle soak | no leak | **3 × 20 cycles** (20.8 / 16.8 / 15.1 s); `warm_count` unchanged per run (1 on fresh runs), `close_count` 0 on fresh runs, `park_count` +19 at the immediate after spec (the 20th park is in flight; the next `before` shows +20); RSS 417664→418692 kB (+1.0 MB), fds 62→62, threads 40→41 |

The manager records `warm_count`, `close_count`, `park_count`, `last_warm_s`,
`last_park_s`, and `last_error` in `spec_response.data.lifecycle`.

### Checks

- **Cold start** — listener 152 ms; warm 5.95 s; cold reset 0.35 s; tick 0; two
  images; `warm_count` 1.
- **Warm reconnect** — `wait_ready` `idle`; `warm_count` 1; reset 0.36 s;
  tick 0.
- **Second client** — `SessionBusy` while the first is active.
- **SIGTERM** — exit 0 in BOOT, WARMING, READY (stop after the warm in the
  idle-close phase), ACTIVE (client saw a disconnect), and IDLE (stop at the end
  of the soak); no `artoo`, port closed, no `172.16.0.2:1337` FCI connection.
- **Fault + retry** — Robotiq serial unplugged: `hardware_fault`,
  `recoverable=True`, process alive. Re-plugged: `reset()` recovered in
  **9.04 s**, tick 0, `warm_count` 2, `close_count` 1, same PID.
- **Arm power-cycle** — first probe `reset()` ok, tick 0; `warm_count` 3,
  `close_count` 2; same PID, no `artoo` restart.
- **20-cycle soak** — three successful runs; the first post-power-cycle attempt
  hit the reflex below; the re-runs passed. Resource deltas above.
- **Config compatibility** — old config without `[lifecycle]` served `ready`
  with the defaults; invalid `[lifecycle]` exited 2 with
  `artoo: unknown key lifecycle.nope` and
  `artoo: lifecycle.idle_grace_s must be finite and positive`, no listener.
- **Idle close** — grace 10 s: after 13 s `close_count` 1, USB camera fds 0,
  FCI `:1337` connection gone, process alive; the next `spec` (which starts a
  warm from BOOT) showed `warming`, `warm_count` 1. The `172.16.0.2:443`
  connections in `ss` are the arm's web/telemetry and are not the FCI link.

### One-off reflex after the arm power-cycle

The first soak attempt after the arm power-cycle failed because the station was
in FAULT with:

```
reflex: move_to failed: ControlException: libfranka: Move command aborted:
motion aborted by reflex! ["joint_motion_generator_acceleration_discontinuity"]
control_command_success_rate: 0.96
```

The reflex happened on a `move_to` (the reset/park motion) right after the arm
power-cycle, probably the joint lock/unlock transient. The station handled it
correctly: retryable `hardware_fault`, process stayed up, `last_error` set,
`wait_ready` raises from FAULT. The soak passed three times on re-runs (fresh
station). The reflex-specific retry through `reset()` from FAULT was not
exercised on that process; the same retry path was exercised by the Robotiq
fault above. If the reflex recurs, inspect the reset/park motion
(`reset_relative_dynamics` / the arm's joint state) — it is not a lifecycle
state-machine failure.

### Observability notes for future runs

- **BOOT is not wire-readable.** Any client handshake in BOOT starts the warm
  (`try_reserve`), so the first post-grace `spec` shows `warming` (or `ready`).
  The idle-close evidence is `close_count` 1, the released arm/cameras checked
  on `bb8` before connecting, and the next `spec` showing the new warm.
- **Spec-only client + immediate reconnect** can transiently return
  `SessionBusy` (the close/release is asynchronous); a 1 s retry succeeds. The
  test script now sleeps/retries.
- **Spec right after a `hardware_fault`** can briefly read `active` while the
  manager finishes the fault; `last_error` is already set and a second later it
  reads `fault`; the retry confirms the path.
- **After the 20-cycle soak**, an immediate `after` spec can show `state:
  active` and `park_count` one short (the last park is still in flight); the
  next `before` shows the full +20. Sleep 1 s before reading it.
- **`ss -tn | grep 172.16.0.2`** matches the arm's web (443); the FCI control
  link is `172.16.0.2:1337`. Use `:1337` for the arm-release check.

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

Record the observed numbers next to the target table; M4 hardware-complete as of
2026-12-16 (results above).
