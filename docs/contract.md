# neodroid wire contract, v1.0 (M0)

This file is the frozen interface between the station (`artoo`) and the
client (`threepio`). The M0 implementation is a mock station only; the wire
contract must not change when the real Franka station lands.

Anything not written here is an implementation decision. If an implementer
needs to change this file, they report it to the lead instead of changing it.

**Additive M4 changes (2026-12):** `hardware_fault` (recoverable) and the
optional `spec_response.data.lifecycle` object. No existing message, field, or
timing rule changed; a v1.0 client still connects and runs.

**Additive next-session changes (2026-12):** the manifest value
`observation/joint_target` (the last commanded joint target) and
`spec_response.data.cadence` (`"clock"`, the default, or `"client"`, opt-in via
`[server] cadence`). A v1.0 client ignores both; the default timing rules below
are unchanged.

---

## 1. Transport

One WebSocket connection per session, default `ws://<host>:9090`.

- **Text message**: exactly one UTF-8 JSON object (`{"type": ...}`). Numbers
  must be finite; `NaN`/`Inf` are invalid.
- **Binary message**: exactly one image frame, layout in §2.
- The **server** sends an observation only in response to `reset` or `step`.
  It may send `status`, `error`, and `closed` at any time.
- The **client** sends one request at a time. It must not send a second
  request before the observation for the first arrives.
- WebSocket ping/pong keepalive is enabled with a 1 s interval; a peer that
  misses three consecutive pings is considered dead.

Default ports: station `9090`; mock station `9090` on `127.0.0.1`.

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

`reset`, `step`, and `spec` carry `"seq"`: an integer in `0..2**64-1`.
`hello` and `close` carry no `seq`. The station echoes the request's `seq`
as `request_seq`; M0 does not enforce that the client increments it by one.
A `step` before the session's first `reset` is a `protocol` error (the
request has no tick sequence to belong to).

### `hello` (must be the first message)

```json
{"type": "hello", "api_version": "1.0",
 "client": {"name": "threepio", "version": "0.1.0"},
 "rate_hz": 15.0,
 "config": {"image_width": 320, "image_height": 180}}
```

`rate_hz` is the requested control rate. The station may clamp it and reports
the effective rate in the manifest. `config.image_width`/`image_height` are
the requested stream resolution; the station may clamp them. In M0 the mock
station reports its configured values and does not negotiate; runtime clamping
lands with the hardware station in M1.

### `reset`

```json
{"type": "reset", "seq": 0}
```

Resets the station to its reset pose, starts a new tick sequence, and returns
one observation with `tick = 0` and `prev_action = null`.

### `step`

```json
{"type": "step", "seq": 1, "action": [0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]}
```

The action is the canonical flat vector declared by the manifest (`shape
[8]`: 7 normalized joint velocities + 1 gripper position). `"action": null`
means "hold": the station keeps the previous target.

### `spec`

```json
{"type": "spec", "seq": 2}
```

### `close`

```json
{"type": "close"}
```

---

## 4. Server → client messages

### `welcome`

```json
{"type": "welcome", "api_version": "1.0", "session_id": "3f2c...",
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
- `warnings` is a list of warning codes active for this observation.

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
          "build": {"artoo": "0.1.0", "protocol": "1.0"}}}
```

`lifecycle` is additive (M4): `state` is one of `boot`, `warming`, `ready`,
`active`, `idle`, `fault`, `closing`; the counters and timings are station
diagnostics. A client that does not know the object ignores it.

`cadence` is additive (next session): `"clock"` is the default fixed-grid
behaviour described in §7; `"client"` is the opt-in mode in which the station
applies each step on arrival and answers immediately, and the client owns the
period. `achieved_rate_hz`, `n_ticks` and `late_actions` count every step
request in both modes; they are not a timing guarantee in client mode.

### `error`

```json
{"type": "error", "code": "session_busy", "message": "...", "recoverable": false}
```

The server sends `error` and then closes the connection. A client must treat
`recoverable: false` as terminal; `recoverable: true` means the client may
reconnect and retry (for example `hardware_fault` after the bench is fixed).
The WebSocket close code is a normal `1000`; the error code is in the message,
not in the close frame.

M4 adds one recoverable code, `hardware_fault`, and the additive
`spec_response.data.lifecycle` object. Existing messages, fields, and their
semantics are unchanged; a 1.0 client that sees an unknown error code maps it
to its generic station error.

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
  "station": "mock",
  "api_version": "1.0",
  "rate_hz": 15.0,
  "capabilities": ["reset", "step", "spec"],
  "action": {
    "shape": [8],
    "dtype": "float32",
    "names": ["joint_velocity_1", "joint_velocity_2", "joint_velocity_3",
              "joint_velocity_4", "joint_velocity_5", "joint_velocity_6",
              "joint_velocity_7", "gripper_position"]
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
  "build": {"artoo": "0.1.0", "protocol": "1.0", "station_config": "mock-v0"}
}
```

- `dtype` is one of `float32`, `float64`, `int64`, `uint8`, `bool`.
- `shape` is the per-key element shape; scalar diagnostics use `[]`.
- `observations` and `cameras` are policy keys. `diagnostics` are the
  `neodroid/*` keys. A client must reject a manifest with an unknown dtype,
  a negative shape, or a camera encoding other than `rgb8`.
- The action names are informational; the canonical order is the list order.

---

## 6. Action semantics (M0 mock station)

The mock applies DROID's action convention so clients can be developed
against realistic values:

```
v = action[:7]; g = action[7]
if max(|v|) > 1: v = v / max(|v|)        # normalize; count it
q_target = clip(q + 0.2 * v, joint_limits)
q = q + 0.35 * (q_target - q)            # first-order mock plant
gripper = clip(g, 0, 1)                  # mock: adopted immediately
```

`"action": null` holds the previous target (the plant continues to relax
toward it). Non-finite values or a wrong length are an `invalid_action`
error.

---

## 7. Timing and late actions

The station owns the cadence. The hardware is warmed on demand: the
handshake (`hello`/`welcome`) is answered before the station is warm, and the
first `reset` may wait for the lifecycle to acquire the hardware. Clients use a
bounded readiness timeout for that wait (see `threepio.Robot`).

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
  observation-capture intervals, in milliseconds, since `reset` (the
  reset-to-first-tick interval is included); it is `0.0` with fewer than two
  intervals.

**Client cadence (additive, `[server] cadence = "client"`).** The station
applies every step on arrival and sends the observation immediately; it does
not wait for a grid boundary and does not emit or count `late_action`. The
client owns the loop period. Because the observation is then captured at the
apply, a client that needs a fresh state at its next cycle start should send a
hold step (`action: null`, which reuses the previous target) and read the
observation from that response; the m3_policy neodroid adapter does this when
the `spec` reports `cadence: "client"`. The default remains `"clock"` and the
§7 rules above are exactly the clock behaviour.

---

## 8. Error codes

| code | meaning | recoverable |
|---|---|---|
| `api_version` | client protocol major version mismatch | false |
| `session_busy` | another client owns the station | false |
| `protocol` | malformed message, wrong order, unknown type | false |
| `invalid_action` | action is not a list of 8 numbers (wrong length or type) | false |
| `action_timeout` | no request within the hard timeout | false |
| `internal` | station bug | false |
| `hardware_fault` | arm, camera, or gripper unavailable/failed (retryable) | true |
| `closed` | station is shutting down | false |

Client exception mapping (implemented in `threepio`):

| wire code | exception |
|---|---|
| `session_busy` | `SessionBusy` |
| `api_version`, `protocol`, `invalid_action` | `ProtocolError` |
| `action_timeout` | `ActionTimeout` |
| `internal`, `hardware_fault`, `closed`, unknown | `StationError` |

---

## 9. Session lifecycle

1. Client connects.
2. Client sends `hello`. Server checks `api_version` major == `1`; replies
   `welcome` with the manifest, or `error`.
3. Client may send `reset` (recommended first request) and `step` requests.
   With the M4 lifecycle station, the hardware may still be warming; `reset`
   waits for it and returns `hardware_fault` if the warm fails.
4. Client sends `close`; server replies `closed` and closes.
5. If the client disappears, the server drops the session, parks and keeps the
   hardware warm for the configured idle grace, then releases it and returns to
   "waiting for a client". The M0 mock has no hardware to release.

Only one client may own a session. A second connection receives
`session_busy` and is closed immediately.

---

## 10. Frozen Python interfaces

### `neodroid_protocol.types`

```python
API_VERSION: str  # "1.0"
PROTOCOL_MAJOR: int  # 1
FRAME_MAGIC: int  # 0x4E
FRAME_VERSION: int  # 1
ENCODING_RGB8: int  # 0
DEFAULT_PORT: int  # 9090


@dataclass(frozen=True)
class ValueSpec:
    shape: tuple[int, ...]
    dtype: str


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
    action: ValueSpec
    action_names: tuple[str, ...]
    observations: Mapping[str, ValueSpec]
    diagnostics: Mapping[str, ValueSpec]
    cameras: Mapping[str, CameraSpec]
    build: Mapping[str, str]


@dataclass(frozen=True)
class FrameHeader:
    key: str
    obs_seq: int
    t_capture_ns: int
    width: int
    height: int
    encoding: int = ENCODING_RGB8


class ErrorCode(str, Enum): ...  # the codes in §8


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

## 11. Acceptance tests (per package)

`neodroid-protocol`
- round-trip every message through `dumps`/`loads`;
- frame round-trip, including a 320×180 payload and a bad-magic rejection;
- manifest round-trip and validation failures (unknown dtype, negative shape,
  bad encoding);
- `is_compatible_version("1.x")` true, `"2.0"` false, garbage false.

`artoo` (mock)
- starts on an ephemeral port, accepts one client, rejects a second with
  `session_busy`;
- `reset` returns tick 0 with `prev_action = null`;
- 20 steps return monotonically increasing ticks and well-formed
  observations;
- an invalid action closes with `invalid_action`;
- a client that stops sending triggers `action_timeout`;
- spec response fields are present and finite.
- the lifecycle station answers `hello` before the hardware is warm, returns a
  retryable `hardware_fault` when warm fails, parks/pauses after a session, and
  closes after the idle grace (fake ports and a fake clock).

`threepio`
- manifest validation rejects a bad manifest;
- `reset()`/`step()` assemble the obs dict with the declared shapes/dtypes;
- `step(None)` sends `action: null`;
- action validation rejects wrong length/non-finite;
- error codes map to the documented exceptions;
- `ChunkedPolicy` pops one action per `step()` and refreshes at the horizon;
- end-to-end against `artoo.mock` (skipped if `artoo` is not installed).
