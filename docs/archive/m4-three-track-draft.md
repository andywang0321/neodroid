# M4 — recording, lifecycle, and packaging (scope, goal, plan)

**Status: DRAFT for sign-off (2026-12-04).** M3 is concluded: the π0.5-DROID
pilot behaved comparably on the rebuilt and official stacks. M4 is the
operational milestone: turn the validated station into something a lab can
leave running, record with, and reinstall without a manual shell session.

This document owns scope, decisions, and acceptance. Implementation details
live in the code and the per-track docs (`docs/lifecycle.md`,
`docs/recording.md`, `docs/install.md`).

---

## 1. Goal

Make `neodroid` a **daily-driver data-collection station**:

> An always-on `artoo` on `bb8` opens its hardware only when a client needs it,
> stays warm for fast reconnects, records episodes into a LeRobotDataset
> (v3 target; format and training consumer per P9), and serves those datasets
> to the client — and the whole station can be reinstalled from a clean `bb8`
> with one documented procedure.

M4 answers three questions:

1. **Lifecycle** — can the station stay up across client churn, arm power
   cycles, and idle periods without a human restarting `artoo`?
2. **Recording** — can a policy run at 15 Hz while the station records
   720p episodes that load and decode as LeRobotDataset v3, and can the
   training stack we actually use consume that data?
3. **Packaging** — can a fresh `bb8` (or a second station) be brought up from
   the repo without repeating the M1 manual install, and can a user install
   the client normally?

Recording is only useful if something can train on it. §3.2 records a real
conflict: the design chose LeRobot v3, but the pinned openpi checkout
(`215abfb`) pins LeRobot **v2.1** and cannot read v3. Settling the training
consumer is decision **P9** and the first thing W0 resolves.

**Non-goals (explicitly out of M4).**

- Teleoperation and IK. M4 records policy/scripted rollouts; a human-demo
  collection path is a later milestone (see §7, risk R7).
- Depth, stereo pairs, JPEG/compressed policy streaming, multi-station,
  multi-client, cloud upload, dataset viewer, or a training pipeline.
- Controller gain changes; M4 does not reopen M2 fidelity.
- Publishing `neodroid-artoo` to PyPI; it remains an image/service install.
- A statistical data-quality study. M4 proves the pipeline end to end.

---

## 2. What "done" means (acceptance)

M4 is complete when the following are true. The three gates can ship
separately (M4a/M4b/M4c) but M4 as a milestone requires all three.

### M4a — lifecycle (station stays up)

1. `artoo` starts with **no hardware connected** and starts listening
   immediately; a missing arm, camera, or gripper is a recoverable station
   state, not an exit.
2. On client demand the station connects the hardware, and a first `reset()`
   succeeds. Measured cold connect-to-ready time is recorded; the target is
   **≤ 15 s** from a cold process (to be replaced by the measured number).
3. After the client disconnects the station parks the arm, keeps the hardware
   warm for an **idle grace** (default 300 s), then releases the cameras,
   gripper, and arm. A reconnect inside the grace reaches `reset()` in **≤ 2 s**.
4. Cameras stop grabbing during idle while their SDK handles stay open (or
   are cheaply reopened); measured idle CPU is reported.
5. A failed connect or a mid-session hardware fault returns a structured,
   retryable `hardware_fault` error, stops safely, and leaves the process
   serving; the next client can retry. No reflex or fault requires a
   process restart to recover.
6. SIGTERM exits 0 in every state (boot, warming, active, idle) and releases
   all hardware; no orphaned threads, SDK handles, or partial recordings.
7. Soak: 20 connect → reset → step → disconnect cycles, and one arm
   power-cycle, with no leaked handles, no growing memory, and no manual
   intervention.

### M4b — recording and datasets

1. Recording is **opt-in** and controlled by the client; off by default.
2. While recording, the station captures **1280×720 RGB** per camera at the
   station cadence (15 Hz), while the policy stream stays the unchanged
   320×180 (the ZED already captures HD720; the stream is a resize of the
   same grab — no second camera open).
3. A recording run holds the control cadence: achieved rate **≥ 14.8 Hz**,
   no new reflex/abort, and step-latency distribution not materially worse
   than the same run with recording off (report both).
4. Each dataset is a **valid LeRobotDataset at the version P9 chooses** (v3
   target; v2.1 export if that is the consumer) and loads with a pinned
   loader release: `LeRobotDataset`, episode metadata, videos decode at
   15 fps, frame counts equal the recorded tick counts, numeric stats are
   finite.
5. The dataset's **training consumer is settled (P9) and proven**. If the
   decision is openpi, the W0 spike must account for the pinned checkout
   being a LeRobot **v2.1** consumer: either record a compatible layout, ship
   a small exporter, or land an openpi/lerobot upgrade. The gate is a real
   batch construction with the chosen consumer, not a schema review.
6. Datasets are stored on `bb8` (not on the client), listed and downloaded
   over the dataset service; a download to `chopper` loads on the other
   machine. Deleting a dataset is explicit and leaves no partial tree.
7. Recording survives the normal failure modes: client disconnect during an
   episode finalises or discards it deterministically (no half-written
   dataset that the loader accepts), disk-full is caught before it corrupts
   an episode, and a failed episode is labelled with its outcome.
8. A real session records **at least 10 episodes across at least 2 tasks**
   (short episodes are fine), and the full list/download/load path is
   exercised on `bb8` and `chopper`.

### M4c — packaging, install, docs

1. A clean `bb8` install is **one documented procedure** (script plus the
   unavoidable vendor steps) producing a managed `artoo` in the mode chosen
   in P2 (systemd by default); after a reboot the station is listening with
   no login shell and no manual `uv run`.
2. The install pins the same software M1/M3 validated: franky wheel for the
   robot's server version, ZED SDK/PyZED, Robotiq driver, pyarrow/PyAV —
   and fails loudly on a version mismatch instead of at first motion.
3. Client install is normal: `neodroid-threepio` wheel installs into a clean
   venv with only its declared dependencies; `neodroid-artoo` is not on
   PyPI and is not required by clients.
4. `scripts/check.sh` is green in CI; the release checklist builds the client
   and protocol wheels; version numbers stay in lockstep.
5. Docs updated: `docs/contract.md` v1.1, `docs/lifecycle.md`, `docs/recording.md`,
   `docs/install.md`, M4 result section, README status.
6. The M3 scratch runner has a home: the policy rollout/record example lives
   in `neodroid/examples/`; `m3_policy` is archived or referenced, not
   required for daily use.

---

## 3. Scope

### 3.1 Lifecycle (server)

The current `artoo` CLI builds and connects every port before serving and
exits if anything fails. M4 replaces that with a hardware manager:

```
BOOT (listening, no hardware)
  ├─ warm_on_boot (optional, default on) → WARMING
  └─ client hello while idle → WARMING
WARMING: connect arm, cameras, gripper
  ├─ ok → READY (arm holds current pose)
  └─ fail → FAULT (structured, retryable)
READY: client reset() → ACTIVE
ACTIVE: step loop; recording optional
  ├─ disconnect/timeout → STOPPING (smooth stop, park)
  └─ fault → FAULT
STOPPING → IDLE (hardware warm, cameras paused, arm at park pose)
IDLE: client connects → READY (fast path)
      grace expires → CLOSING → BOOT
FAULT: human fixes; next client retries WARMING
```

Decisions to settle: warm at boot vs strictly lazy; grace duration; park pose
(default = DROID reset pose); camera pause vs close; retry/backoff. The
contract stays one client; `session_busy` is unchanged.

The client must not hang on a cold connect: either the station pre-warms in
the background and `welcome` is only a few milliseconds away, or `threepio`
grows an explicit readiness timeout. The current 5 s socket timeout is too
short for a cold hardware open; this is a concrete change in M4.

### 3.2 Recording (server) and dataset schema

Capture resolution: the ZED backend already captures **HD720 (1280×720) at
30 fps** and resizes each `read()` to the configured stream size. Recording
therefore needs the *pre-resize* frame; the camera port grows an optional
full-resolution frame (or a separate `read_full()`) rather than a second
camera open. The fake camera produces the same two resolutions.

Recorded data per tick (sidecar and LeRobot features):

| recorded item | where | notes |
|---|---|---|
| `exterior_image_1_left` | video, 720p | scene ZED |
| `wrist_image_left` | video, 720p | wrist ZED |
| `joint_position` | parquet float32 (7) | measured at capture |
| `gripper_position` | parquet float32 (1) | 0 = open, DROID convention |
| `actions` | parquet float32 (8) | canonical policy action (7 joint velocity + gripper) |
| `success` | parquet float32 (1) | episode outcome label (1.0 / 0.0); ignored by the policy loader |
| `task` | parquet/tasks | required language string |
| tick, capture/apply ns, applied target, warnings, prompt, stack/commit/config hash, camera serials | diagnostics sidecar | outside the LeRobot tree |

Video timestamps are nominal (`frame_index / fps`); wall-clock capture/apply
times and late-action markers live in the sidecar, so a training loader never
depends on our clock.

The action feature is **`actions` (plural)** in openpi's DROID LeRobot
convention: `LeRobotDROIDDataConfig` repacks `"actions": "actions"` and uses
`action_sequence_keys=("actions",)`. Standard LeRobot uses `action`; openpi's
DROID conversion example uses `actions`. If the training consumer changes,
W0 re-checks the names against that loader; the names are not frozen until P9
is settled.

**The v2.1/v3 conflict (P9).** The pinned openpi checkout (`215abfb`) imports
`lerobot.common.datasets.lerobot_dataset` and pins lerobot commit `0cf8648`
(2025-05-28), whose `CODEBASE_VERSION` is **v2.1**. It cannot read a v3
dataset. The design chose exact v3; M4 must not silently produce data the
trainer cannot open. Options:

- (a) record **v2.1** for openpi now (contradicts the v3 decision, but is the
  only format the pinned trainer reads);
- (b) record **v3** and add a small **v2.1 export** for training;
- (c) record **v3** and land a separate openpi/lerobot **v3 upgrade** before
  training.

W0 creates a two-episode dataset with the proposed writer and tries to load
it in both the v3 environment and the pinned `chopper` environment, then
picks. A v2.1-only recorder is easy today but likely throwaway; a v3 recorder
without a consumer is a data island. Recommendation: (b) if fine-tuning is
imminent and the export is small, otherwise (c) with the upgrade scheduled
before any collection campaign.

Known schema constraint if the consumer is openpi: its repack transform
requests `exterior_image_2_left`, which our two-camera station does not have.
`DroidInputs` ignores that view (the third image is masked), but
`RepackTransform` indexes every mapped key, so a missing key is a `KeyError`.
W0 must choose one: record a placeholder/duplicated `exterior_image_2_left`
feature, or ship a one-line reduced openpi config. Recommendation: a tiny
placeholder image feature (constant, negligible size) so the stock
`pi05_droid_finetune` config loads unchanged; confirm with the loader.

Write path: one writer process/thread on `bb8`, incremental parquet rows and
PyAV H.264 video, Welford numeric stats, per-episode finalisation, explicit
disk-space guard (default: refuse to start below 10 GB free; stop if it drops
below 2 GB). One mp4 per episode per camera is the simplest crash-safe
variant; consolidation into shared shards is optional if the loader demands
LeRobot's consolidated layout. W0 decides with a real load test, not from the
spec.

Recording API: `record_start(dataset, task)` appends an episode to a named
dataset (created on first use); `record_stop(outcome)` finalises it. The
client sees a context manager (`robot.recording(...)`) and simple
`datasets()/download_dataset()/delete_dataset()` helpers; `threepio` stays
numpy + websocket-client + stdlib HTTP.

### 3.3 Dataset service

- Datasets live on `bb8` under a configurable root (default
  `/var/lib/neodroid/datasets` or `/data/neodroid`), one directory per
  dataset, appendable across sessions.
- A small HTTP service on a separate port (default 9091) serves
  `GET /datasets` (JSON) and `GET /datasets/<name>/download` (tar.gz), plus
  an explicit delete command. It is read-mostly, single-client, and does not
  share the WebSocket.
- No dataset bytes cross the control WebSocket; the control plane stays
  small and the frozen protocol stays fast.
- Retention: keep until explicitly deleted (M4), with disk guard; no silent
  GC. A retention policy can be added when the storage budget is known.

### 3.4 Wire contract v1.1 (additive)

Recording and datasets need new messages, so the frozen v1.0 contract gains
an additive v1.1: `record_start`/`record_started`, `record_stop`/
`record_stopped`, `dataset_list`/`dataset_list_response`,
`dataset_delete`/`dataset_deleted`; capability flags `"record"` and
`"datasets"`; error codes `hardware_fault` (recoverable) and
`recording_error`; optional manifest service info. Existing v1.0 messages are
unchanged and a 1.0 client must still connect and run (capability-gated new
APIs, compatibility test). `PROTOCOL_MAJOR` stays 1. This is additive only:
if a change would alter an existing message, field, or timing rule, stop and
escalate rather than editing v1.0 semantics.

The dataset service binds to the station's LAN address, is read-only for
listing/download, and is never exposed to the internet.

### 3.5 Packaging and install

- **Station**: `deploy/` with an install script, systemd unit, udev rule for
  the Robotiq adapter, `artoo.toml` template, and a hardware preflight.
  The script installs the uv environment, the franky wheel for the detected
  server version, Robotiq and recording dependencies; ZED SDK/driver remain
  a documented vendor step unless the install can automate them safely.
- **Client**: build `neodroid-threepio` + `neodroid-protocol` wheels; clean-venv
  install check; a GitHub release artifact. PyPI publish is deferred unless
  requested.
- **CI**: the existing `check.sh` (ruff, mypy, tests) on a GitHub runner with
  a Python matrix for the client floor.
- **Docs**: the four docs listed in acceptance, plus an M4 result section and
  a fresh-install drill recorded in the doc.

### 3.6 Policy runner

The M3 runner (`m3_policy`) becomes `neodroid/examples/policy_rollout.py` (or
`examples/` equivalent) using `threepio` + `threepio.droid` + the new
recording context manager. It is an example, not a shipped dependency:
openpi/torch stay out of `threepio`. The DROID baseline bridge stays in
`validation/` as archived evidence.

---

## 4. Work packages

| package | deliverable | files (new/changed) | depends on |
|---|---|---|---|
| **W0 decisions + spikes** | contract 1.1 shape, deployment choice, lifecycle defaults, dataset schema; v3 writer spike loaded by pinned `lerobot`; openpi loader spike on `chopper`; 720p encode benchmark on `bb8`; cold/warm connect timings | this doc + spike notes | — |
| **W1 contract + protocol** | new messages, capabilities, error codes, optional manifest services, old-client compatibility tests, codec/manifest validation | `neodroid-protocol` | W0 |
| **W2 lifecycle** | hardware manager + state machine, background warm-up, park/grace/pause, fault recovery, CLI/service rewrite, fake-clock tests | `artoo/lifecycle.py`, `config.py`, `cli.py`, tests | W0 |
| **W3 recorder** | full-res camera frame path, tick tap, v3 writer (parquet/video/stats/tasks/meta), provenance sidecar, disk guard, abort/finalise rules, `scripts/dataset_check.py` loader check, fake + real format tests | `artoo/recording/*`, `cameras/*`, `station.py`, `scripts/dataset_check.py`, tests | W1, W2 |
| **W4 dataset service + client** | HTTP service, list/download/delete, `threepio` recording context + dataset helpers, mock end-to-end tests | `artoo/datasets.py`, `threepio/*`, tests | W1, W3 |
| **W5 deploy** | `deploy/` install script, systemd unit, udev rule, toml template, preflight, clean-install drill | `deploy/`, scripts | W2, W3 |
| **W6 release + docs** | wheels, CI, version-check script, docs, README, M4 result | repo-wide | W1–W5 |
| **W7 hardware validation** | lifecycle timings/soak, 10-episode 2-task recording, download + load on chopper, openpi batch, reboot drill | evidence in `validation/` | W2–W6 |

**Order:** W0 → W1 and W2 in parallel → W3 → W4 in parallel with W5 → W6 →
W7. W1/W2/W3 need no arm time; the arm is only needed for W7 and a short W2
smoke. Do not let packaging block recording validation.

---

## 5. Decisions

Resolved by the M3 conclusion:

- [x] The controller and client behaviour are good enough to build on; M4 does
      not reopen M2/M3 fidelity questions.
- [x] Recording is server-side, opt-in, 720p RGB, no depth (design §9).
- [x] Datasets are served to clients on a separate port (design §9).
- [x] The station process should stay up and open hardware on demand with an
      idle grace (initial spec and design §7).

Proposed, awaiting sign-off:

- [ ] **P1** — Additive wire contract v1.1, capability-gated; v1.0 clients
      still run. (§3.4)
- [ ] **P2** — Station deployment is **systemd + pinned uv environment** on
      `bb8`, not a Docker image. Rationale: the ZED/GPU/USB and franky/RT
      stack is what M1/M3 validated on the host; a container adds device
      passthrough and image size for no control-fidelity gain. Docker can
      return later as a distribution format. (Alternative: Docker now.)
- [ ] **P3** — Record 720p video features; feature names follow the consumer
      chosen in P9. If openpi, use its DROID names (`exterior_image_1_left`,
      `wrist_image_left`, `joint_position`, `gripper_position`, `actions`)
      plus a placeholder/duplicate `exterior_image_2_left` so
      `pi05_droid_finetune` loads without edits. (§3.2)
- [ ] **P4** — Dataset transfer is HTTP + tar.gz on port 9091; storage on
      `bb8`; keep until explicit delete with disk guard. (§3.3)
- [ ] **P5** — Lifecycle: background warm-up at boot, 300 s idle grace, park
      at the DROID reset pose, cameras pause grabbing during idle, retry on
      next client. (§3.1)
- [ ] **P6** — Record one dataset per task, append episodes across sessions;
      task string required at `record_start`; every episode carries its
      outcome (`success`/`failure`/`aborted`).
- [ ] **P7** — No teleop/IK in M4. The recording pipeline is validated on
      policy/scripted rollouts; human-demo collection is a later milestone.
- [ ] **P8** — Build wheels + GitHub release in M4; PyPI publishing deferred.
- [ ] **P9** — Dataset format and training consumer: v3 + v2.1 export, v3 +
      openpi upgrade, or v2.1 only. This is the highest-risk decision and W0
      answers it with a real load test. (§3.2)

Open questions with technical consequences (W0 must answer):

1. **Dataset format vs training consumer.** The pinned openpi is a LeRobot
   v2.1 consumer, so the design's exact-v3 choice cannot be trained on as-is.
   Confirm which path P9 takes: v2.1 export, openpi upgrade, or v2.1
   recording. This is the difference between "trainable" and "a folder of
   videos".
2. **OpenPI schema details.** Once P9 picks the consumer, confirm the exact
   feature names (`actions` vs `action`), image vs video feature dtype, and
   whether the stock `pi05_droid_finetune` config loads a 2-camera dataset.
3. **Encode budget on `bb8`.** Two 720p H.264 streams at 15 Hz may steal CPU
   from the 1 kHz controller. W0 benchmarks PyAV `libx264` (preset/crf) and
   possibly `h264_nvenc`; the fallback is a bounded frame queue with
   post-episode encoding, at the cost of disk. Acceptance is measured, not
   assumed.
4. **LeRobot v3 write variant.** Per-episode mp4/parquet files vs shared
   shards; the spec permits both, the loader is the judge. Known v3 footguns
   are non-monotonic DTS on concatenation and stale temp directories.
5. **ZED SDK automation.** How much of the ZED install can the deploy script
   safely own (SDK download, `get_python_api.py`, driver), and which parts
   stay a documented human step?
6. **Dataset naming/storage budget.** Default root and free-space threshold;
   is `/var/lib` acceptable or should datasets live on a dedicated disk?
7. **Client readiness timeout.** Keep the 5 s default and require pre-warm,
   or add an explicit `readiness_timeout`/`wait_ready()` to `threepio`?

---

## 6. Risks and mitigations

| risk | why it matters | mitigation |
|---|---|---|
| R1 v3 format drift / wrong assumptions | a dataset that does not load is a wasted arm session | W0 writer spike loaded by pinned `lerobot`; golden tiny-dataset test; validate on real data before collecting 10 episodes |
| R2 openpi/LeRobot v2.1 vs v3 | the pinned trainer cannot read the agreed v3 format, so the data is unreadable where it matters | W0 load test against the pinned `chopper` environment; P9 decides export/upgrade/format before W3 |
| R3 encode steals control CPU | dropped ticks corrupt the dataset and the policy run | background thread + bounded queue; benchmark; acceptance measures 15 Hz with recording on; post-episode fallback |
| R4 lifecycle faults strand the arm | a stuck service is worse than a manual station | state machine with explicit STOPPING/FAULT; fake-clock and fake-port tests; 20-cycle soak; SIGTERM test in every state |
| R5 contract change breaks 1.0 clients | existing scripts and the M3 runner must keep working | additive messages only, capability flags, old-client compatibility test in `check.sh` |
| R6 disk fills during collection | corrupt episode or lost session | preflight free-space check, per-episode guard, finalise-then-check, explicit delete |
| R7 no teleop means no human demos | M4's recorder may not produce training data for a *new* task | state this limitation; M4 validates the pipeline on policy/scripted episodes; teleop is the next milestone (or explicitly pulled into M4 if demo collection is the real goal) |
| R8 packaging drifts from validated versions | "works on my bb8" at first motion | pin franky by server version, ZED SDK, Robotiq, pyarrow/PyAV; preflight runs before serving; clean-install drill |
| R9 two-camera vs three-camera DROID | stock openpi config repacks a third view | placeholder/duplicate third feature, or a documented one-line config; W0 decides |

---

## 7. Rough timeline

| stage | time | arm time |
|---|---|---|
| W0 decisions + format/encode/openpi/connect spikes | 2–3 days | ~1 h (connect timing) |
| W1 contract + W2 lifecycle (fakes, tests) | 3–5 days | none |
| W3 recorder (fakes, format tests) | 4–6 days | none |
| W4 dataset service + client + W5 deploy | 3–5 days | none |
| W6 release + docs | 2–3 days | none |
| W7 hardware validation (lifecycle soak, 10 episodes, download, reboot) | 2–3 days | ~3–5 h |

These are estimates; R1/R2 can move W3 materially, and R3 can force the
post-episode encoding fallback.

---

## 8. Approval checklist

- [x] M3 concluded; recording/lifecycle/packaging are the M4 scope.
- [ ] Goal and non-goals accepted.
- [ ] P1 contract v1.1 additive accepted.
- [ ] P2 deployment choice accepted (systemd vs Docker).
- [ ] P3 recording schema + third-view decision accepted.
- [ ] P4 dataset service/storage accepted.
- [ ] P5 lifecycle defaults accepted.
- [ ] P6 dataset/episode organisation accepted.
- [ ] P7 teleop out of M4 accepted.
- [ ] P8 release/publishing scope accepted.
- [ ] P9 dataset format/training consumer accepted.
- [ ] W0 spikes scheduled; arm time requested only after W0.

**No implementation starts until W0 answers the open questions and this
checklist is signed off.**
