# SpaceMouse teleoperation and recording

`examples/teleop.py` is the operator program for the M5 data-collection
station. It reads a 3Dconnexion SpaceMouse on the **client machine**, sends
the twist to the station as a `cartesian_velocity` action at 15 Hz, and drives
server-side recording from the keyboard. The station solves the IK, applies
the motion and writes the dataset; this helper only reads the device and names
episodes.

The operator runs the helper on the client machine (`chopper`, or a laptop on
the lab network) — **not** on `bb8`. The SpaceMouse is plugged into that client
machine; the dataset is written on `bb8`.

## Before you start

1. The station is running on `bb8` (`artoo --config artoo.toml`) and was
   started with the hardware station config — the mock station advertises only
   `joint_velocity`, so the helper refuses to drive it.
2. `[server] cadence = "client"` is set in `bb8`'s `artoo.toml` (the intended
   teleop mode; see [Cadence](#cadence)). The helper reads the cadence from
   `spec` and follows either setting.
3. For recording, the station has the recorder: `manifest.recording.formats`
   is non-empty (`v2.1`, `v3.0`) and `[datasets]` is configured on `bb8` (see
   [`recording.md`](recording.md)).
4. **Only one client session at a time.** The station serves one session; a
   second connection is rejected with `session_busy`. Do not run the policy
   runner, a scripted replay or a second teleop helper while teleoperating.
5. The arm workspace is clear and the hardware e-stop is within reach.

## Install on the client machine

`pyspacemouse` is an optional dependency of this example, not of `threepio`.
From a checkout on the client:

```bash
cd ~/neodroid
uv sync --group dev            # threepio + numpy from the workspace
uv pip install --python .venv/bin/python pyspacemouse
```

Run the helper with the venv interpreter, not `uv run`:

```bash
.venv/bin/python examples/teleop.py --help
```

`uv run` re-syncs the venv and would remove the manually installed
`pyspacemouse`; if that happened, run the `uv pip install` line again.

`pyspacemouse` pulls in `hidapi` (wheels bundle the C library). No 3Dconnexion
driver or 3DxWare is needed.

- **Linux:** reading the device needs permission on its `/dev/hidraw*` node.
  Install a udev rule for 3Dconnexion's vendor id (`256f`) and re-plug:

  ```bash
  echo 'SUBSYSTEM=="hidraw", ATTRS{idVendor}=="256f", MODE="0660", TAG+="uaccess"' | sudo tee /etc/udev/rules.d/50-spacemouse.rules
  echo 'SUBSYSTEM=="usb", ENV{DEVTYPE}=="usb_device", ATTRS{idVendor}=="256f", MODE="0660", TAG+="uaccess"' | sudo tee -a /etc/udev/rules.d/50-spacemouse.rules
  sudo udevadm control --reload-rules && sudo udevadm trigger
  ```

- **macOS:** HID access can require **Input Monitoring** permission for the
  terminal application (System Settings → Privacy & Security → Input
  Monitoring). Grant it and restart the terminal if the device is not found.

Check the device before starting a session:

```bash
.venv/bin/pyspacemouse --list-connected
```

The helper opens the first connected device unless `--device NAME` or
`--device-index N` selects another.

## Run

Recording into a dataset (the normal M5 session):

```bash
cd ~/neodroid
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090 \
    --dataset pick-block --task "pick up the block" --format v3.0
```

Teleop only (no dataset; nothing is recorded):

```bash
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090
```

`--host` defaults to `10.42.0.1` and `--port` to `9090`; use the station's
`[server]` address and port. `--help` lists every flag.

| flag | default | meaning |
|---|---|---|
| `--host` | `10.42.0.1` | station host |
| `--port` | `9090` | station WebSocket port |
| `--rate` | `15.0` | control rate in Hz: the loop period in client cadence and the `hello` rate |
| `--dataset` | — | dataset to record into; omit for teleop only |
| `--task` | — | task string stored with each episode; required with `--dataset` |
| `--format` | `v3.0` | dataset format; must be in `manifest.recording.formats` |
| `--device` | first device | pyspacemouse device name (e.g. `SpaceNavigator`) |
| `--device-index` | auto | index among identical connected devices; a UniversalReceiver's 6-axis interface is index 4 |
| `--axis-convention` | `ros` | SpaceMouse axis convention: `ros`, `hid_z_up`, `hid`, `unity`, `legacy` |
| `--tune-port` | `0` (off) | serve the tuning page on `127.0.0.1:PORT` |
| `--tuning` | — | tuning profile JSON: loaded at startup, saved on each change |
| `--deadband` | `0.05` | per-axis deadband: `|value| <= deadband` becomes 0 |
| `--invert` | — | comma list of axes to flip: `x,y,z,rx,ry,rz` |
| `--no-gripper-toggle` | off | mouse buttons do not toggle the gripper |

On start the helper connects, waits for the station to be ready, checks that
`cartesian_velocity` is advertised, validates `--format` against the station,
reads the cadence, prints a short banner and opens the SpaceMouse:

```text
[connected] ws://10.42.0.1:9090  rate 15 Hz  cadence client
recording dataset 'pick-block' format v3.0, task 'pick up the block'
keys: [space/enter] start/reset  [s] stop success  [f] stop failure  [r] redo  [q] quit
```

The helper fails early (exit code 2) with a clear message when the station
does not advertise `cartesian_velocity`, when `--dataset` is passed to a
station with no recording capability, or when `--format` is not advertised.

**Universal Receiver.** A 3Dconnexion Universal Receiver exposes five HID
interfaces with the same VID/PID. `pyspacemouse.open()`'s default
`device_index=0` opens one that carries no axis data (the axes stay 0 and the
arm does not move while the keyboard still works). On Linux the helper reads
each interface's HID report descriptor and opens the one with the Generic
Desktop multi-axis input (`Usage Page 1 / Usage 8`); on the current `chopper`
that is `/dev/hidraw6`, `--device-index 4`. If auto-selection is not possible
(e.g. another OS), pass `--device-index 4` (or `--device`).

## After a station fault

If the station is in `fault` (for example a camera failed to open during a
re-warm), the helper prints `[fault] hardware_fault: ...` and retries the
warm-up with one `reset` — from `fault`, `reset` is what triggers the warm
(the same rule as `docs/lifecycle.md`). If the retry fails too, the helper
exits with the fault message: fix the hardware, then run it again; or restart
`artoo`. `wait_ready()` alone never retries a warm.

## Keys

| key | action |
|---|---|
| `space` or `enter` | start an episode: reset the station, then (with `--dataset`) `start_recording` |
| `s` | stop the in-progress episode and commit it as **success** (`success = 1.0`) |
| `f` | stop the in-progress episode and commit it as **failure** (`success = 0.0`) |
| `r` | redo: discard the in-progress episode, reset, and start a new episode in the same dataset |
| `q` | quit: discard any in-progress episode, close the session, exit 0 |
| `Ctrl-C` | same as `q`: discard any in-progress episode, close, exit 0 |

- **Nothing is sent to the station until the first `space`.** The helper only
  reads the SpaceMouse and the keyboard before that; it prints
  `[waiting] press space to reset the arm and start`. The station rejects a
  `step` before its first `reset`.
- The reset motion is not part of an episode; recording starts after the reset.
- `space` while an episode is in progress is ignored with a note — press `s`,
  `f` or `r` first.
- Without `--dataset`, `space` only resets and `s`/`f`/`r` print a note and do
  nothing.
- `s`/`f`/`r` with no episode in progress print a note and do nothing.
- **Quitting discards an in-progress episode.** To keep the recording, commit
  it with `s` or `f` first. A failed attempt you want to keep in the dataset is
  `f`; an attempt you want to throw away is `r`.
- A recording the station aborted (for example the disk guard) is reported and
  forgotten; press `space` to start a new episode.

Typical output (`N` is the station's episode index for the dataset):

```text
[episode 3] started (dataset pick-block, v3.0)
[gripper] closed
[warning] ik_failure
[gripper] open
[episode 3] stopped success, 142 frames
[exit] quit requested
```

`frames` is the number of recorded steps, not the reset tick. Episodes append
to the dataset across sessions; the dataset format is fixed when the dataset
is created. See [`recording.md`](recording.md) for the dataset layout, the
outcome label and the dataset service.

## SpaceMouse axes and `--invert`

Each tick the helper sends one 7-vector
`[linear x, linear y, linear z, angular x, angular y, angular z, gripper]`
in `action_mode="cartesian_velocity"` (the last component is the gripper,
`0.0` open / `1.0` closed).

| SpaceMouse axis (`pyspacemouse` state) | action component |
|---|---|
| `x` | linear x |
| `y` | linear y |
| `z` | linear z |
| `roll` | angular x (`rx`) |
| `pitch` | angular y (`ry`) |
| `yaw` | angular z (`rz`) |

- The helper opens the device with `--axis-convention ros` (ROS REP 103, the
  same frame as the robot base): X forward (push the cap away), Y left, Z up,
  roll/pitch/yaw about X/Y/Z (right-handed). `pyspacemouse`'s own default
  (`legacy`) is *not* consistent — it swaps the `roll`/`pitch` labels and gets
  the yaw sign wrong — which is why the helper does not use it. The table
  above names the state fields *after* the convention; `--axis-convention`
  also accepts `hid_z_up`, `hid`, `unity` and `legacy`.
- Each axis is in `[-1, 1]`. The helper does not guess the orientation of the
  device relative to the robot base frame: if an axis moves the arm the wrong
  way, flip it with `--invert`, or use the [live tuning page](#live-tuning-page).
- `--invert` takes a comma list from `x,y,z,rx,ry,rz`, e.g.
  `--invert x,rz`; only the named axes change sign.
- Every axis is clamped to `[-1, 1]`. Values with `|value| <= deadband`
  (default `0.05`) become `0.0`; raise `--deadband` if the cap drifts, lower
  it if small deflections do not move the arm.
- The station normalizes the linear and angular triples separately (L2 norm
  when > 1) and scales them to DROID's per-tick maxima: `0.075 m` linear and
  `0.15 rad` angular per tick. At 15 Hz a full deflection held for a second is
  about `1.1 m/s` or `2.2 rad/s`; small deflections scale linearly. Start
  gently and verify the direction with small motions before committing an
  episode.
- Either mouse button toggles the gripper on its **press edge** (any button
  going from up to down). A held button does not repeat; pressing both at the
  same moment toggles once; releasing does nothing. The gripper starts open
  (`0.0`). `--no-gripper-toggle` disables the buttons.
- On a UniversalReceiver the helper uses the receiver's **2-button report map**
  (bits 0 and 1 of report 3's first byte). `pyspacemouse`'s 15-button
  UniversalReceiver table indexes bytes the 2-bit report does not have and
  raised `IndexError` (`SpaceMouse read failed: list index out of range`) on a
  button press, which ended the session; the helper replaces that map on open.

## Live tuning page

`--tune-port PORT` serves a small, self-contained page on
`http://127.0.0.1:PORT/` from the helper process (loopback only, no extra
dependencies, no station commands):

- live device-axis bars — see which axis a physical deflection drives;
- for each action component (`x, y, z, rx, ry, rz`) pick the source device
  axis and the sign;
- deadband, linear gain and angular gain sliders (`0.05..1.0`). Gain scales
  the command within the station's step: the station clamps a triple's norm
  at 1, so values below 1 are slower, 1 is the manifest maximum (`0.075 m`
  linear / `0.15 rad` angular per tick);
- edits are a local draft: the whole tuning is sent in one `POST /api/tuning`
  when you press **Apply changes**, and takes effect on the next tick (no
  restart, no reset). `Reset form` drops the draft and shows the last applied
  tuning. The page polls `/api/state` only for the live axis bars and never
  overwrites the form, so a poll can never revert an edit.

Only this client's mapping changes: start/stop/record stay on the keyboard and
the page never talks to the station. `--tuning PATH` loads a JSON profile at
startup and saves each applied tuning (for example
`--tune-port 8765 --tuning ~/.config/neodroid/teleop.json`). Without
`--tuning` the tuning lives for the run only. Responses carry
`Cache-Control: no-store`; reload the page after updating the helper.

```bash
.venv/bin/python examples/teleop.py --host 10.42.0.1 --port 9090 \
  --tune-port 8765 --tuning ~/.config/neodroid/teleop.json
# then open http://127.0.0.1:8765/ in a browser on chopper (or forward the port)
```

## Cadence

The helper reads `spec.cadence` once at startup and prints it in the banner.

- **`client`** (intended for teleop; `bb8`'s `artoo.toml` uses
  `cadence = "client"`): the station applies each step when it arrives and
  answers immediately. The helper owns the period: after each tick it sleeps
  to the next `1 / rate` deadline using `time.monotonic`. If a tick overruns a
  whole period, the missed deadline is skipped — the helper never fires a
  catch-up burst.
- **`clock`** (the station default): the station paces every step to its
  fixed grid and the helper does not sleep. `late_action` warnings mean a step
  arrived after its deadline; the first steps after `record_start` can be late
  because the reset and recording capture take time. Use `client` cadence for
  teleoperation.

The helper sends an action on every tick, including when nothing is being
recorded and when no key was pressed: a centred SpaceMouse is the zero (hold)
action. A suspended client, a stopped process or a dropped network stops the
steps; the station then ends the session on its `action_timeout` (2 s) and the
lifecycle parks the arm ([`lifecycle.md`](lifecycle.md)).

## Safety

Teleop relies on the station and the arm, not on the helper:

- **Joint limits** are checked by the station for every target (including the
  IK's joint-limit margin). **The arm's reflexes** (collision / force) and the
  **hardware e-stop** stay active. Keep the e-stop in reach and the workspace
  clear.
- **No deadman and no workspace box.** Any non-zero deflection is commanded
  continuously; the spring-loaded cap recentres when released and the helper
  then sends zero. Never hold the cap deflected, rest an object on the mouse,
  or leave the helper running unattended.
- **No hand on the mouse is not a guard:** the loop keeps streaming at 15 Hz
  with zero twist, so the arm holds position rather than stopping. To stop the
  arm, press the e-stop, or `q`/`Ctrl-C` (the station parks when the session
  ends).
- After pressing `space`, verify axis directions and speeds with small
  deflections; use `--invert` to fix a reversed axis.
- The gripper button toggles; it is not hold-to-close. Watch the fingers before
  toggling.
- Only one client session at a time: no other teleop helper, policy runner or
  replay while this one is connected.
- If you quit or Ctrl-C during an episode, the in-progress episode is
  discarded, never committed as a success. `s`/`f` commit it; `r` discards it.

## Reading the output

The helper prints only state changes and key events; it does not print every
tick.

| line | meaning |
|---|---|
| `[connected] ... cadence ...` | session started; the station's cadence is shown |
| `[episode N] started (dataset ..., ...)` | reset done and `record_start` accepted |
| `[gripper] closed` / `[gripper] open` | a button press toggled the gripper |
| `[warning] CODE` | a station warning new to this tick (see below) |
| `[episode N] stopped success, M frames` | episode committed with `success = 1.0` (`failure` for `f`) |
| `[episode N] discarded (redo)` / `(quit)` | in-progress episode dropped, nothing committed |
| `[episode N] recording is no longer active on the station` | the station aborted the recording; the handle was forgotten |
| `[note] ...` | a key did nothing; `[error] ...` a recoverable error or a failed step |
| `[exit] quit requested` / `[exit] interrupted: ...` | loop ended; the session is closed and the arm parked |

Warnings printed by the helper:

| warning | meaning | what to do |
|---|---|---|
| `ik_failure` | the station's IK found no valid solution; it held the previous joint target and the session continues | steer back toward the middle of the workspace |
| `late_action` | a step missed its clock deadline (clock cadence, or a slow client) | use `cadence = "client"`; check the client machine and network load |
| `recording_aborted` | the station aborted the recording (disk guard or fault); the handle is forgotten | check the station log and free disk space; start a new episode with `space` |

While an episode is recording the helper also reads `spec` every 15 ticks (about
a second at 15 Hz). If the station reports `recording.active == false` while the
helper still holds the handle, it forgets the handle and reports it — the
episode was not committed by the helper.

Exit codes: `0` clean quit (`q` or `Ctrl-C`), `1` a station/session error or a
SpaceMouse read error, `2` a usage or setup problem (bad flags, missing
`pyspacemouse`, no device, unsupported station or format).

## Troubleshooting

| symptom | cause | fix |
|---|---|---|
| `teleop: pyspacemouse is not installed; run ...` | optional dependency missing (or removed by `uv sync`) | run the `uv pip install --python .venv/bin/python pyspacemouse` line; run the helper with `.venv/bin/python`, not `uv run` |
| `teleop: could not open a SpaceMouse: ... No connected or supported devices found` | the mouse is not on this machine, or no permission | plug it into the client; Linux udev rule; macOS Input Monitoring; check `.venv/bin/pyspacemouse --list-connected`; select with `--device` / `--device-index` |
| the mouse opens (`UniversalReceiver found`) and the keyboard works, but the arm does not move and no `ik_failure` warning appears | a UniversalReceiver exposes several HID interfaces; `device_index=0` is not the 6-axis one and reads all-zero axes | the helper auto-selects the 6-axis interface on Linux; otherwise pass `--device-index 4` |
| `teleop: the station does not advertise the 'cartesian_velocity' action mode` | the mock station (`artoo-mock`), or an old station | run the hardware station (`artoo --config artoo.toml`); the mock advertises `joint_velocity` only |
| `teleop: the station reports no recording capability (recording.formats is empty)` | `--dataset` passed to a station without a recorder | run teleop-only without `--dataset`, or start the full station (see above) |
| `teleop: --format 'v2.1' is not available on the station; choose from [...]` | the station does not advertise that format | use one of the listed formats; an existing dataset's format is fixed — use its format |
| `teleop: session_busy: ...` | another client holds the station | close the other client (policy runner, replay, another teleop); wait a second and retry |
| `teleop: cannot connect to ws://...: ...` | station not running, wrong host/port, or network | check the `artoo` log on `bb8`; `--host` / `--port`; `ping` the station |
| `teleop: the station did not become ready within ...` or `reset failed: hardware_fault...` | the station is cold or in a hardware fault | wait for the warm to finish / clear the fault in Desk; the first reset also has a readiness wait; then start the helper again |
| `[warning] ik_failure` | near joint limits or a singularity | steer back; the arm holds its previous target; the session continues |
| `[warning] late_action` | steps arrive after the station's grid deadline | set `cadence = "client"` in `artoo.toml`; if it persists in client cadence, check the client CPU/network |
| `[warning] recording_aborted` and `recording is no longer active` | station aborted the episode (disk guard, fault) | check the station log and `[datasets]` free space; the episode was not committed; `space` starts a new one |
| `[error] session failed: ...` then exit 1 | the session ended (disconnect, timeout, protocol, hardware fault) | the helper discarded any in-progress episode and closed; fix the station and restart the helper |
| keys do nothing, no echo | stdin is not an interactive terminal (redirected, piped, background) | run in a normal terminal window; `Ctrl-C` is caught, `Ctrl-Z` is not — do not suspend the helper mid-session |
| arm moves the wrong way | axis sign / device orientation | `--invert x` or `--invert x,rz`; or re-map it live on the tuning page (`--tune-port`) |
| pressing a SpaceMouse button ended the session (`SpaceMouse read failed: list index out of range`) | `pyspacemouse`'s 15-button UniversalReceiver map does not fit the receiver's 2-bit button report | fixed: the helper replaces it with the 2-button map (LEFT/RIGHT) on open — update the client |
| arm does not move for small deflections | deadband too high | lower `--deadband` (default 0.05) |
| gripper does not toggle | `--no-gripper-toggle`, or the wrong device | drop the flag; check `--device` / `--device-index`; a held button does not repeat |
| `teleop: stdin is not a terminal` | stdin is not a TTY | run the helper in an interactive terminal |
| station times out with `action_timeout` | the helper stopped sending for over 2 s (suspend, kill, network drop) | do not suspend the client mid-session; restart the helper (the station parks when the session ends) |
| dataset is empty after quitting | the episode was in progress; `q` / `Ctrl-C` discards | commit with `s` or `f` before `q` |

## Related

- [`recording.md`](recording.md) — the dataset, the recording API and the
  dataset HTTP service.
- [`architecture.md`](architecture.md) — what the station does with a
  `cartesian_velocity` action (the IK and the canonical joint-velocity action
  that is recorded).
- [`lifecycle.md`](lifecycle.md) — warm / active / idle / park, the 2 s action
  timeout and the retryable `hardware_fault`.
- [`hardware-deploy.md`](hardware-deploy.md) — installing and running `artoo`
  on `bb8`.
