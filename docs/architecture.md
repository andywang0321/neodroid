# neodroid architecture

Three Python distributions in one uv workspace and a hardware-facing station.

```
client process                                bb8 (station)
threepio.Robot  ──── WebSocket :9090 ────►  artoo: lifecycle server → session → HardwareStation
policy / script                              arm (franky) · two ZEDs · Robotiq 2F-85
                                             neodroid-protocol on both sides
```

## Packages

| distribution | import | runs on | responsibility |
|---|---|---|---|
| `neodroid-protocol` | `neodroid_protocol` | both | message codec, image frame layout, manifest model, error codes — stdlib only |
| `neodroid-artoo` | `artoo` | `bb8` | config, station, hardware backends, lifecycle server, CLI, mock station |
| `neodroid-threepio` | `threepio` | client | synchronous `Robot`, manifest validation, observation assembly, DROID adapters, `ChunkedPolicy` — numpy + websocket-client only |

`tests/test_architecture.py` enforces the import direction, the file and
function budgets, and that hardware SDKs are imported only inside their backend
modules. `artoo` is the composition root: config → ports → `HardwareStation` →
session → lifecycle server. `neodroid_protocol` is the only shared code.

## Control core

DROID's controller is

```
tau = (Jᵀ Kx J + diag(Kq)) (q_d − q) − (Jᵀ Kxd J + diag(Kqd)) q̇ + tau_coriolis
```

`artoo` does not reimplement it. It uses `franky.JointImpedanceTrackingMotion`
directly — the wrapper `JointImpedanceTracker` is avoided because it does not
expose the torque conditioning below. The gains are DROID's:

| gain | value |
|---|---|
| joint stiffness `Kq` | `[40, 30, 50, 25, 35, 25, 10]` Nm/rad |
| joint damping `Kqd` | `[4, 6, 5, 5, 3, 2, 1]` Nms/rad |
| Cartesian stiffness `Kx` | `[400, 400, 400, 15, 15, 15]` N/m, Nm/rad |
| Cartesian damping `Kxd` | `[37, 37, 37, 2, 2, 2]` |

`compensate_coriolis=True`; gravity is added by the control box, as in DROID.
The motion is started with `robot.move(motion, asynchronous=True,
limit_rate=True, cutoff_frequency=100.0)`, which applies DROID's rate limit and
100 Hz low-pass to the torque stream. The target is an absolute joint position
published with `motion.set_reference(JointReference(q=q_d))`; it is held (ZOH)
until the next action.

Every session reset is a `JointMotion` to the reset pose
`[0, −π/5, 0, −4π/5, 0, 3π/5, 0]` at `reset_relative_dynamics`
(default 0.1), followed by starting the impedance motion at that pose.
The station sets `robot.relative_dynamics_factor = 1.0` at connect so the
configured reset factor is absolute (franky multiplies the two factors). The
reset pose can be overridden with `robot.reset_joints`.

Other hardware calls: collision behaviour is DROID's 40 Nm / 40 N on every
joint and axis; the end-effector load (1.1 kg, CoM `[0, 0, 0.057]`) is set in
Desk because franky cannot set it — the config values are provenance only; a
reflex is recovered with `recover_from_errors()` before the next motion;
stopping is `robot.stop()` then `robot.join_motion()`.

Known, accepted deltas to DROID: the Coriolis model (libfranka's internal model
vs Pinocchio) and franky's per-cycle torque-rate limiter. The replay A/B
against the Polymetis reference measured the resulting controller agreement;
that evidence is in the archive.

## Action semantics

The canonical action is a flat float32 vector of 8 values: 7 normalized joint
velocities + 1 gripper position. The client sends it with `step`; `null` means
"hold the previous target".

1. The station reads the measured joints `q` at apply time (not from the
   observation the policy saw).
2. `v = v / max(max|v|, 1)`: DROID's global normalization. A clip where
   `max|v| > 1` is applied and counted in `spec.action_normalizations`.
3. `q_d = q + 0.2 · v` — an absolute joint target, held until the next action.
4. If `q_d` is not at least 0.01 rad inside the DROID joint limits, the action
   is rejected as `invalid_action`; it is not clipped.
5. `q_d` is set as the impedance reference.
6. Gripper `g` is clipped to `[0, 1]`: **0 = open, 1 = closed**. It maps to
   Robotiq position bits `round(255·g)`; speed and force come from
   `[gripper]` (defaults 150 / 100 of 255). The command is non-blocking, and
   the observed gripper position is `bits / 255`.

The target and the measured joint state are both in the observation:
`observation/joint_position` and `observation/joint_target`.

## Observations and images

`threepio.Robot` returns one dict of numpy arrays. Policy keys:

| key | shape | dtype | meaning |
|---|---|---|---|
| `observation/joint_position` | `(7,)` | float32 | measured joint position, rad |
| `observation/joint_velocity` | `(7,)` | float32 | measured joint velocity, rad/s |
| `observation/gripper_position` | `(1,)` | float32 | 0 = open, 1 = closed |
| `observation/joint_target` | `(7,)` | float32 | last commanded joint target |
| `observation/wrist_image_left` | `(180, 320, 3)` | uint8 | wrist ZED, RGB |
| `observation/exterior_image_1_left` | `(180, 320, 3)` | uint8 | scene ZED, RGB |

Diagnostics live under their own namespace: `neodroid/tick`,
`neodroid/t_capture_ns`, `neodroid/dt_ns`, `neodroid/request_seq`,
`neodroid/prev_action_seq`, `neodroid/prev_action_t_apply_ns`.

The manifest — sent in `welcome` — declares every key, shape, dtype and camera
size; the client builds its observation from the manifest, not from fixed
names. Cameras capture HD720 and are resized to the configured stream size
(default 320×180). One RGB8 frame per camera is sent per observation, as a raw
binary frame after the JSON; no JPEG and no free-running stream.

## Session and timing

One WebSocket connection, one client, one session. A second connection gets
`session_busy`. `reset` returns tick 0; each `step` returns the next
observation. `spec` returns rate, counters and lifecycle state.

Two pacing modes, selected with `[server] cadence`:

- **`clock` (default)** — the station owns the cadence: step `k` has deadline
  `t0 + k / rate_hz`. A late action still applies, is reported with a
  `late_action` warning, and is counted; an action later than
  `action_timeout_s` (default 2.0 s) ends the session with `action_timeout`.
- **`client`** — the station applies each step on arrival and answers
  immediately; the client owns the period and no `late_action` is counted.
  A client that wants a fresh observation at the start of its next cycle sends
  a hold step (`action: null`) first.

`spec` reports `control_rate_hz`, `cadence`, `achieved_rate_hz`, `n_ticks`,
`late_actions`, `action_normalizations`, `tick_jitter_ms`, the `lifecycle`
block and build versions. Counters reset with `reset`.

## Lifecycle

The station is always on. `artoo` starts the WebSocket listener before opening
any hardware, warms the arm, cameras and gripper in the background, keeps them
warm across sessions, and releases them after an idle grace. The states are
`BOOT`, `WARMING`, `READY`, `ACTIVE`, `IDLE`, `FAULT`, `CLOSING`; a fault is a
retryable state, not a process exit. The full state machine, `[lifecycle]`
configuration and measured timings are in [`lifecycle.md`](lifecycle.md).
Hardware operations run off the event loop; a station-level lock serialises
reset and release.

## Safety

- Server-owned: the client's action is validated (`finite`, shape 8) and
  checked against the joint limits; a target out of bounds is `invalid_action`.
- No software torque clipping beyond franky's own safety; DROID's torque
  limits are enforced by the control box. Collision behaviour is DROID's
  40 Nm / 40 N.
- A reflex or non-zero robot error ends the session with a retryable
  `hardware_fault`; the arm is recovered on the next `reset`.
- A missing request ends the session after `action_timeout_s` and the station
  parks; a client disconnect parks the arm and starts the idle grace.
- E-stop remains the hardware stop. There is no FK-based workspace box in
  `artoo`; targets are guarded by joint limits and the arm's own reflexes.
- SIGINT/SIGTERM exits 0 from any state and releases the hardware once.

## Hardware

| item | value |
|---|---|
| station PC | `bb8`, Ubuntu 22.04 real-time kernel |
| arm | Franka Emika Panda, FCI `172.16.0.2`; Desk load 1.1 kg / CoM `[0, 0, 0.057]` |
| robot system | 4.2.2 → libfranka server version 5 |
| franky | `franky-control==2.1.0+libfranka.0.9.2`, server-version-5 wheel |
| cameras | wrist ZED-M serial `14452055`, scene ZED 2 serial `23474280`; ZED SDK 5.4.1 |
| gripper | Robotiq 2F-85, Modbus device id 9, `/dev/robotiq` (FTDI `0403:6015`) |
| Python (station) | 3.12 via `uv` |

Installation and configuration are in [`hardware-deploy.md`](hardware-deploy.md);
the `artoo.toml` schema is the config section there, and the wire is
[`contract.md`](contract.md).

## Not implemented yet

Dataset recording and the dataset service, and SpaceMouse teleoperation with
server-side IK, are the next milestone (M5). Their seams — a pluggable action
mode selected at handshake, the canonical 8-vector recorded for every step —
are in [`../design/02-action-modes.md`](../../design/02-action-modes.md) and
[`../design/03-m5-scope.md`](../../design/03-m5-scope.md). Packaging/deployment
automation, multi-client sessions and observers are later work.
