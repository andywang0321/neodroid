# neodroid wire contract, v2.0

This file is the frozen interface between the station (`artoo`) and the
client (`threepio`), including the optional HTTP dataset service. Version 2.0
is a clean break: there are no v1.0 clients to support, so fields that made
sense only in v1 are gone rather than kept as aliases.

Anything not written here is an implementation decision. If an implementer
needs to change this file, they report it to the lead instead of changing it.

---

## 1. Transport

One WebSocket connection per session, default `ws://<host>:9090`.

- **Text message**: exactly one UTF-8 JSON object (`{"type": ...}`). Numbers
  must be finite; `NaN`/`Inf` are invalid.
- **Binary message**: exactly one image frame, layout in §2.
- The **server** sends an observation only in response to `reset` or `step`.
  It may send `status`, `error`, `recording_error` and `closed` at any time.
- The **client** sends one request at a time. It must not send a second
  request before the reply to the first arrives.
- WebSocket ping/pong keepalive is enabled (station: 10 s interval, 60 s
  timeout; the mock station is tighter). A peer that misses pings is
  considered dead.
- A second connection while one client owns the station gets
  `session_busy` and is closed.

Default ports: station `9090`; dataset HTTP service `9091`.

---

## 2. Image frame layout

Little-endian, packed, no padding:

| field | type | bytes | value |
|---|---|---|---|
| magic | u8 | 1 | `0x4E` (`N`) |
| version | u8 | 1 | `1` |
| encoding | u8 | 1 | `0` = RGB8 |
| key_len | u8 | 1 | length of `key` |
| key | bytes | key_len | observation key, UTF-8 |
| obs_seq | u64 | 8 | request seq of the observation this frame belongs to |
| t_capture_ns | u64 | 8 | monotonic capture time on the station |
| width | u16 | 2 | pixels |
| height | u16 | 2 | pixels |
| payload | bytes | width*height*3 | RGB, row-major, top-left first |

Header size is `24 + key_len` bytes. The payload length is implied by
`width * height * 3`; a frame with a different length is a protocol error.

---

## 3. Client → server messages

`reset`, `step`, `spec`, `record_start`, `record_stop` and `record_discard`
carry `"seq"`: an integer in `0..2**64-1`. `hello` and `close` carry no `seq`.
The station echoes the request's `seq` as `request_seq`. A `step` before the
session's first `reset` is a `protocol` error.

### `hello` (must be the first message)

```json
{"type": "hello", "api_version": "2.0",
 "client": {"name": "threepio", "version": "0.1.0"},
 "rate_hz": 15.0,
 "config": {"image_width": 320, "image_height": 180}}
```

`rate_hz` is the requested control rate. The station serves the rate and the
camera sizes in its manifest; the requested values are informational. There
is no action mode in `hello`: the mode is chosen per step (§3 `step`).

### `reset`

```json
{"type": "reset", "seq": 0}
```

Resets the station to its reset pose, starts a new tick sequence, and returns
one observation with `tick = 0` and `prev_action = null`. The first `reset` on
a cold station may wait for the hardware to warm (bounded by the station's
`connect_timeout_s`); a failed warm is a retryable `hardware_fault`.

If a recording is in progress, `reset` first finalises it as aborted
(`success = 0.0`) and then resets.

### `step`

```json
{"type": "step", "seq": 42, "action_mode": "cartesian_velocity",
 "action": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
```

- `action` is the flat vector declared for `action_mode`
  (`action_mode` shape/names in the manifest).
- `action_mode` is optional and defaults to **`joint_velocity`** — the
  canonical DROID action space. `threepio` always sends it explicitly. An
  unadvertised name ends the session with `unsupported_mode`; a vector whose
  length or values do not fit the mode is `invalid_action`.
- `"action": null` means **hold**: the station keeps the previous target.
  `action_mode` may be omitted with a hold.
- A mode may change from step to step in one session.

### `spec`

```json
{"type": "spec", "seq": 2}
```

### `record_start`

```json
{"type": "record_start", "seq": 3, "dataset": "pick-block",
 "task": "pick up the block", "format": "v3.0"}
```

- `dataset`: a safe name, `^[A-Za-z0-9][A-Za-z0-9._-]*$`. Created on first
  use.
- `task`: the natural-language instruction for this episode (required).
- `format`: `"v2.1"` or `"v3.0"`; **required at dataset creation**. Re-opening
  an existing dataset with another format is `format_mismatch`.
- Requires a preceding `reset` (a current observation).
- Reply: `record_started` or `recording_error`.

### `record_stop`

```json
{"type": "record_stop", "seq": 4, "outcome": "success"}
```

`outcome` is `"success"` or `"failure"`. Reply: `record_stopped` or
`recording_error`.

### `record_discard`

```json
{"type": "record_discard", "seq": 5}
```

Drops the in-progress episode without changing the dataset (the “redo” path).
Reply: `record_discarded` or `recording_error`.

### `close`

```json
{"type": "close"}
```

---

## 4. Server → client messages

### `welcome`

```json
{"type": "welcome", "api_version": "2.0", "session_id": "3f2c...",
 "server": {"name": "artoo", "version": "0.1.0"},
 "manifest": { ...§5... }}
```

### `observation`

```json
{"type": "observation", "request_seq": 1,
 "data": {
   "tick": 1,
   "t_capture_ns": 123456789,
   "dt_ns": 66666667,
   "prev_action": {"seq": 1, "t_apply_ns": 123450000},
   "values": {"observation/joint_position": [0.0, -0.628, ...]},
   "images": [
     {"key": "observation/wrist_image_left", "t_capture_ns": 123456700,
      "width": 320, "height": 180, "encoding": "rgb8", "bytes": 172800}
   ],
   "warnings": ["late_action"]
 }}
```

Rules:

- Exactly one `observation` per `reset`/`step`, immediately followed by one
  binary frame per entry in `images`, in order. `bytes` must equal
  `width*height*3`.
- `dt_ns` is `0` for the reset observation, otherwise the monotonic time since
  the previous observation's `t_capture_ns`.
- `prev_action` is `null` for a reset observation; for a step it is
  `{"seq": <request seq of that step>, "t_apply_ns": <monotonic apply time>}`.
- `warnings` is a list of warning codes active for this observation: e.g.
  `late_action`, `ik_failure`, or `recording_aborted` (the episode was
  finalised with `success=0` mid-step after a write/space failure).

### `status`

```json
{"type": "status", "level": "warning", "code": "late_action",
 "message": "action arrived 21 ms late"}
```

`level` is `"info"` or `"warning"`. Status messages are advisory; they never
replace an observation.

### `spec_response`

```json
{"type": "spec_response", "request_seq": 2,
 "data": {"control_rate_hz": 15.0, "cadence": "clock",
          "achieved_rate_hz": 14.97,
          "n_ticks": 120, "late_actions": 1, "action_normalizations": 0,
          "tick_jitter_ms": 1.4,
          "lifecycle": {"state": "active", "warm_count": 1, "close_count": 0,
                        "park_count": 0, "last_warm_s": 2.4,
                        "last_park_s": null, "last_error": null},
          "recording": {"active": false, "dataset": null, "format": null},
          "build": {"artoo": "0.1.0", "protocol": "2.0"}}}
```

- `lifecycle.state` is one of `boot`, `warming`, `ready`, `active`, `idle`,
  `fault`, `closing`; the counters and timings are station diagnostics.
- `recording` reports the session's recording state: `active`, and the
  dataset name / format while one is open (`null` otherwise).
- `cadence` is `"clock"` (the default fixed grid of §7) or `"client"` (the
  opt-in mode in which the station applies each step on arrival and answers
  immediately; the client owns the period).
- `action_normalizations` counts actions whose vector exceeded the unit
  normalization and was scaled down.

### `record_started`

```json
{"type": "record_started", "request_seq": 3,
 "data": {"dataset": "pick-block", "format": "v3.0",
          "task": "pick up the block", "episode_index": 0}}
```

### `record_stopped`

```json
{"type": "record_stopped", "request_seq": 4,
 "data": {"dataset": "pick-block", "format": "v3.0",
          "episode_index": 0, "outcome": "success", "success": 1.0,
          "frames": 120}}
```

The episode is committed when this is sent. `success` is `1.0` for
`"success"`, `0.0` otherwise. `frames` is the number of recorded steps.

### `record_discarded`

```json
{"type": "record_discarded", "request_seq": 5,
 "data": {"dataset": "pick-block", "format": "v3.0", "episode_index": 1}}
```

### `recording_error`

```json
{"type": "recording_error", "request_seq": 3,
 "code": "format_mismatch", "message": "dataset pick-block is v2.1, not v3.0"}
```

A recording request that failed. It answers the request (same `request_seq`)
and **does not close the session**; the client may continue or retry. Codes:

| code | meaning |
|---|---|
| `invalid_request` | missing or malformed field, or recording is not available on this station |
| `not_recording` | `record_stop` / `record_discard` with no episode in progress |
| `already_recording` | `record_start` while an episode is in progress |
| `invalid_format` | not `"v2.1"` or `"v3.0"` |
| `format_mismatch` | the existing dataset has another format |
| `dataset_error` | the dataset could not be opened or written |
| `insufficient_space` | free space below `datasets.min_free_gb` |

### `error`

```json
{"type": "error", "code": "session_busy", "message": "...", "recoverable": false}
```

The server sends `error` and then closes the connection. A client must treat
`recoverable: false` as terminal; `recoverable: true` means the client may
reconnect and retry (for example `hardware_fault` after the bench is fixed).
The WebSocket close code is a normal `1000`; the error code is in the message,
not in the close frame.

A non-finite number in a JSON message is rejected by the codec and reported as
`protocol`, not `invalid_action`, because it cannot reach the action parser.
The client rejects non-finite actions locally before sending them.

### `closed`

```json
{"type": "closed"}
```

Sent in response to `close`; the server closes after it.

---

## 5. Manifest

```json
{
  "station": "panda",
  "api_version": "2.0",
  "rate_hz": 15.0,
  "capabilities": ["reset", "step", "spec", "record", "datasets"],
  "action_modes": {
    "joint_velocity": {
      "shape": [8], "dtype": "float32",
      "names": ["joint_velocity_1", "joint_velocity_2", "joint_velocity_3",
                "joint_velocity_4", "joint_velocity_5", "joint_velocity_6",
                "joint_velocity_7", "gripper_position"],
      "frame": "joint",
      "normalization": "max_abs",
      "scales": [0.2, 0.2, 0.2, 0.2, 0.2, 0.2, 0.2]
    },
    "cartesian_velocity": {
      "shape": [7], "dtype": "float32",
      "names": ["linear_velocity_x", "linear_velocity_y", "linear_velocity_z",
                "angular_velocity_x", "angular_velocity_y", "angular_velocity_z",
                "gripper_position"],
      "frame": "base",
      "normalization": "l2",
      "scales": [0.075, 0.075, 0.075, 0.15, 0.15, 0.15]
    }
  },
  "observations": {
    "observation/joint_position": {"shape": [7], "dtype": "float32"},
    "observation/joint_velocity": {"shape": [7], "dtype": "float32"},
    "observation/gripper_position": {"shape": [1], "dtype": "float32"},
    "observation/joint_target": {"shape": [7], "dtype": "float32"}
  },
  "diagnostics": {
    "neodroid/tick": {"shape": [], "dtype": "int64"},
    "neodroid/t_capture_ns": {"shape": [], "dtype": "int64"},
    "neodroid/dt_ns": {"shape": [], "dtype": "int64"},
    "neodroid/request_seq": {"shape": [], "dtype": "int64"},
    "neodroid/prev_action_seq": {"shape": [], "dtype": "int64"},
    "neodroid/prev_action_t_apply_ns": {"shape": [], "dtype": "int64"}
  },
  "cameras": {
    "observation/wrist_image_left": {"width": 320, "height": 180, "encoding": "rgb8"},
    "observation/exterior_image_1_left": {"width": 320, "height": 180, "encoding": "rgb8"}
  },
  "recording": {"formats": ["v2.1", "v3.0"], "datasets_port": 9091},
  "build": {"artoo": "0.1.0", "protocol": "2.0", "station_config": "hardware-v1"}
}
```

- `action_modes` maps a mode name to its spec: `shape`, `dtype`, `names`,
  `frame` (`joint` | `base`), `normalization` (`max_abs` | `l2`), and `scales`
  — one value per non-gripper component (the last component is always the
  gripper position). `len(names) == shape[0]`, `len(scales) == shape[0]-1`.
  The mock station advertises `joint_velocity` only; the hardware station also
  advertises `cartesian_velocity`.
- `capabilities` may include `"record"` (the station can record) and
  `"datasets"` (its dataset service is listening). `recording.formats` lists
  the dataset formats it can write; `recording.datasets_port` is the HTTP
  port (0 when the service is disabled).
- `observations` and `cameras` are policy keys. `diagnostics` are the
  `neodroid/*` keys. A client must reject a manifest with an unknown dtype, a
  negative shape, an unknown mode field value, or a camera encoding other than
  `rgb8`.
- `dtype` is one of `float32`, `float64`, `int64`, `uint8`, `bool`.
- `shape` is the per-key element shape; scalar diagnostics use `[]`.

---

## 6. Action semantics

The action is a flat vector in the selected mode; the last component is
always the gripper position (`0` = open, `1` = closed), clipped to `[0, 1]`.
The client may send any advertised mode on any step.

### `joint_velocity` (default)

DROID's action space. 7 normalized joint velocities + gripper.

```
v = action[:7]
v = v / max(max|v|, 1)                   # count it when scaled
q_target = clip(q_measured + 0.2 * v, joint_limits)
q_target = q_target with a 0.01 rad margin check   # outside -> invalid_action
```

`q_measured` is read when the action is applied, not from the observation the
client saw. The station sends the target to the impedance controller and holds
it until the next action.

### `cartesian_velocity`

7 values: 6-DoF end-effector velocity + gripper. The 6-vector is the twist of
the **flange origin** in the **robot base frame**: `[linear xyz, angular xyz]`.

1. Normalize the linear triple by its L2 norm (only when > 1), and the
   angular triple the same way.
2. `delta = [linear * 0.075, angular * 0.15]` — the per-tick end-effector
   displacement (m / rad).
3. Solve the DROID-style constrained least-squares problem for the joint delta
   `dq` (7): `min ||J(q) dq - delta||² + 1e-2 ||dq||²` plus a nullspace term
   (gain 0.025 toward joint zero), with `|dq_i| <= 0.2` and `q + dq` at least
   0.3 rad inside the joint limits. `J` is the base-frame zero Jacobian at the
   flange.
4. `q_target = q_measured + dq`, then the same joint-limit check and gripper
   command as joint mode.
5. The canonical action recorded for the step is the joint-velocity vector
   `dq / 0.2` (8 values with the gripper).

If the IK cannot produce a valid solution, the station keeps the previous
target and reports the `ik_failure` warning in the observation; the session
continues.

### `hold`

`"action": null` keeps the previous target (the plant keeps relaxing toward
it). While recording, a hold step is recorded as the zero joint action with
the measured gripper position.

---

## 7. Timing and late actions

The station owns the cadence by default. The hardware is warmed on demand: the
handshake (`hello`/`welcome`) is answered before the station is warm, and the
first `reset` may wait for the lifecycle to acquire the hardware. Clients use
a bounded readiness timeout for that wait (see `threepio.Robot`).

- After `reset`, the station sets `t0 = now` and the tick counter to `0`.
- Step request `k` (1-based after reset) has deadline
  `t0 + k * period`, where `period = 1 / rate_hz`.
- If the request arrives before the deadline, the station applies it, sleeps
  until the deadline, captures the observation, and sends it.
- If the request arrives after the deadline, the station applies it
  immediately, captures, and sends. The tick is late: the station emits a
  `status` warning `late_action` (once per late tick) and counts it.
- If no request arrives within `action_timeout_s` (default `2.0`) of the last
  observation, the station sends `error` with code `action_timeout` and
  closes.
- All `spec_response` counters are measured since the most recent `reset`.
- `achieved_rate_hz` is `n_ticks / wall_time` since `reset`; it is `0.0`
  before the first step.
- `tick_jitter_ms` is the population standard deviation of consecutive
  observation-capture intervals, in milliseconds, since `reset`.

**Client cadence (`[server] cadence = "client"`).** The station applies every
step on arrival and sends the observation immediately; it does not wait for a
grid boundary and does not emit or count `late_action`. The client owns the
loop period. Because the observation is then captured at the apply, a client
that needs a fresh state at its next cycle start sends a hold step
(`action: null`) and reads the observation from that response.

---

## 8. Error codes

| code | meaning | recoverable |
|---|---|---|
| `api_version` | client protocol major version mismatch | false |
| `session_busy` | another client owns the station | false |
| `protocol` | malformed message, wrong order, unknown type | false |
| `invalid_action` | action does not fit the selected mode (length / type / values) | false |
| `unsupported_mode` | `action_mode` is not in the manifest | false |
| `action_timeout` | no request within the hard timeout | false |
| `internal` | station bug | false |
| `hardware_fault` | arm, camera, or gripper unavailable/failed (retryable) | true |
| `closed` | station is shutting down | false |

Recording-request failures use the non-terminal `recording_error` message
(§4), not this table.

Client exception mapping (implemented in `threepio`):

| wire code | exception |
|---|---|
| `session_busy` | `SessionBusy` |
| `api_version`, `protocol`, `invalid_action`, `unsupported_mode` | `ProtocolError` |
| `action_timeout` | `ActionTimeout` |
| `internal`, `hardware_fault`, `closed`, unknown | `StationError` |

---

## 9. Session lifecycle and recording

1. Client connects.
2. Client sends `hello`. Server checks `api_version` major == `2`; replies
   `welcome` with the manifest, or `error`.
3. Client sends `reset` (recommended first request) and `step` requests.
   The hardware may still be warming; `reset` waits for it and returns
   `hardware_fault` if the warm fails.
4. A recording is a run of the session: `record_start` after a `reset`; each
   subsequent recorded `step` contributes one frame; `record_stop` commits
   the episode, `record_discard` drops it. An episode is
   `(observation, action)` pairs: at `record_start` the station captures the
   pending observation; each recorded `step` pairs that observation with the
   action just applied, and the observation returned by the step becomes the
   new pending observation; `record_stop` drops the trailing observation. The
   reset motion is not part of an episode.
5. A fault, `action_timeout`, or client disconnect while recording finalises
   the in-progress episode as aborted (`success = 0.0`); the dataset is not
   left with partial files.
6. Client sends `close`; server replies `closed` and closes.
7. If the client disappears, the server drops the session, parks and keeps the
   hardware warm for the configured idle grace, then releases it and returns
   to "waiting for a client".

Only one client may own a session. A second connection receives
`session_busy` and is closed immediately.

---

## 10. Dataset service (HTTP)

When the station advertises `"datasets"` in `capabilities`, an HTTP service
listens on `recording.datasets_port` (default 9091) on the same host.

- `GET /datasets` → `200`
  `{"datasets": [{"name": "pick-block", "format": "v3.0", "episodes": 3,
  "frames": 401, "tasks": ["pick up the block"], "size_bytes": 123456789}]}`
- `GET /datasets/<name>/download` → `200`, `application/gzip`, a tar.gz of the
  dataset directory, `Content-Disposition: attachment; filename="<name>.tar.gz"`.
- `DELETE /datasets/<name>` → `200` `{"deleted": "<name>"}`.
- Unknown dataset → `404`; a malformed name → `400`; errors are JSON
  `{"error": "..."}`.

A dataset is a LeRobot dataset directory (v2.1 or v3.0) plus a
`meta/neodroid/` sidecar. The service only lists, archives and deletes; it
never serves partial `.partial` files. Dataset bytes never travel over the
control WebSocket.

---

## 11. Frozen Python interfaces

### `neodroid_protocol.types`

```python
API_VERSION: str  # "2.0"
PROTOCOL_MAJOR: int  # 2
FRAME_MAGIC: int  # 0x4E
FRAME_VERSION: int  # 1
ENCODING_RGB8: int  # 0
DEFAULT_PORT: int  # 9090
DEFAULT_DATASETS_PORT: int  # 9091
RECORDING_FORMATS: tuple  # ("v2.1", "v3.0")


@dataclass(frozen=True)
class ValueSpec:
    shape: tuple[int, ...]
    dtype: str


@dataclass(frozen=True)
class ActionModeSpec:
    shape: tuple[int, ...]
    dtype: str
    names: tuple[str, ...]
    frame: str  # "joint" | "base"
    normalization: str  # "max_abs" | "l2"
    scales: tuple[float, ...]


@dataclass(frozen=True)
class RecordingSpec:
    formats: tuple[str, ...] = ()
    datasets_port: int = 0


@dataclass(frozen=True)
class CameraSpec:
    width: int
    height: int
    encoding: str = "rgb8"


@dataclass(frozen=True)
class Manifest:
    station: str
    api_version: str
    rate_hz: float
    capabilities: tuple[str, ...]
    action_modes: Mapping[str, ActionModeSpec]
    observations: Mapping[str, ValueSpec]
    diagnostics: Mapping[str, ValueSpec]
    cameras: Mapping[str, CameraSpec]
    recording: RecordingSpec
    build: Mapping[str, str]


@dataclass(frozen=True)
class FrameHeader:
    key: str
    obs_seq: int
    t_capture_ns: int
    width: int
    height: int
    encoding: int = ENCODING_RGB8


class ErrorCode(str, Enum): ...  # the codes in §8, including UNSUPPORTED_MODE


def is_compatible_version(version: str) -> bool: ...
```

### `neodroid_protocol.codec`

```python
def dumps(message: Mapping[str, Any]) -> str: ...
def loads(text: str) -> dict[str, Any]: ...  # raises ValueError
def encode_frame(header: FrameHeader, payload: bytes) -> bytes: ...
def decode_frame(data: bytes) -> tuple[FrameHeader, bytes]: ...  # raises ValueError
```

### `neodroid_protocol.manifest`

```python
def manifest_to_dict(manifest: Manifest) -> dict[str, Any]: ...
def manifest_from_dict(data: Mapping[str, Any]) -> Manifest: ...  # raises ValueError
def validate_manifest(manifest: Manifest) -> list[str]: ...  # [] means valid
```

---

## 12. Acceptance tests (per package)

`neodroid-protocol`
- round-trip every message through `dumps`/`loads`;
- frame round-trip, including a 320×180 payload and a bad-magic rejection;
- manifest round-trip and validation failures (unknown dtype, negative shape,
  bad encoding, bad action mode, bad recording spec);
- `is_compatible_version("2.x")` true, `"1.0"` false, garbage false.

`artoo` (mock)
- starts on an ephemeral port, accepts one client, rejects a second with
  `session_busy`;
- `reset` returns tick 0 with `prev_action = null`;
- 20 steps return monotonically increasing ticks and well-formed
  observations; a step's `action_mode` defaults to `joint_velocity` and an
  unadvertised mode is `unsupported_mode`;
- an invalid action closes with `invalid_action`;
- a client that stops sending triggers `action_timeout`;
- spec response fields are present and finite, including `recording`.

`artoo` (hardware, fake ports)
- the lifecycle station answers `hello` before the hardware is warm, returns a
  retryable `hardware_fault` when warm fails, parks/pauses after a session, and
  closes after the idle grace (fake ports and a fake clock);
- recording: both formats, append across sessions, discard, abort; the
  dataset HTTP service lists/downloads/deletes; the cartesian mode drives
  through the same impedance target as an action.

`threepio`
- manifest validation rejects a bad manifest;
- `reset()`/`step()` assemble the obs dict with the declared shapes/dtypes;
- `step(None)` sends `action: null`; `step(action, action_mode=...)` sends the
  mode and validates the shape against the manifest;
- action validation rejects wrong length/non-finite; unknown mode is
  `ProtocolError`;
- error codes map to the documented exceptions; `recording_error` raises
  `RecordingError` and leaves the session usable;
- recording helpers send `record_start` / `record_stop` / `record_discard`
  and parse the replies; dataset helpers speak HTTP;
- `ChunkedPolicy` pops one action per `step()` and refreshes at the horizon;
- end-to-end against `artoo.mock` (skipped if `artoo` is not installed).
