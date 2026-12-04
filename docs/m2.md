# M2 — replay A/B against the Polymetis reference

**Goal.** Replay the exact action streams that Polymetis received on the real
arm through the `neodroid` station, record the resulting trajectories, and
decide go/no-go on control fidelity before investing in policy parity (M3).

**Inputs.** The three reference recordings captured on `bb8` (see
`validation/polymetis_reference/SESSIONS.md`):
`reference_recordings/poly_{hold,step,smooth}.npz` (+ `.json`). Each contains
the per-tick `v_action` (7 normalized joint velocities), `q`, `dq`, the
absolute `q_d` Polymetis used, phases, timing, and torque columns.

**Outputs.** One neodroid recording per stream plus an A/B report:
`ab/neo_hold.{npz,json}`, `ab/hold.{md,json}` (and the same for step/smooth),
with a pass/fail verdict against the criteria below.

**No protocol or client changes.** The driver is a `threepio` client; the
station is the M1 `artoo`. The A/B toolkit (`polyref`) lives in
`validation/polymetis_reference`, outside the shipped packages.

---

## Replay contract (frozen)

Driver: `polyref/neo_record.py`, run as `python -m polyref.neo_record`.

```text
--ref PATH        reference recording (.npz; .json beside it optional)
--host HOST       station host (default 127.0.0.1)
--port PORT       station port (default 9090)
--out PREFIX      output recording prefix (writes PREFIX.npz/.json)
--rate HZ         client handshake rate (default 15.0)
--timeout S       client timeout (default 30.0)
--notes TEXT      free-form provenance stored in the metadata
--yes             skip the safety confirmation (moves the arm)
--no-align        skip the M2.1 start-pose preposition (debugging only)
--align-tolerance FLOAT   start-pose tolerance in rad (default 0.005)
--max-align-ticks INT     preposition budget (default 60)
```

**Start-pose alignment (M2.1).** After `reset()` the arm usually sits at a
slightly different pose than the reference recording's `q[0]` (the Polymetis
reset stopped 0.016–0.030 rad short of `RESET_JOINTS`). Unless `--no-align`,
the driver prepositions with `v = clip((q_ref0 − q)/0.2, −1, 1)` until
`max|q − q_ref0| <= --align-tolerance` (default 0.005 rad) or the
`--max-align-ticks` budget (60) is exhausted; failure aborts before recording.
The `align` metadata block stores the target, tolerance, ticks used, and the
initial/final error.

**Phase-correct replay (M2.1).** Reference row `k` is the state *before*
action `k` is sent. The driver records the same phase: row `k` uses the
observation produced by action `k−1` (row 0 uses the post-reset/post-align
observation), then sends action `k`; every action including 0 is replayed. The
recorded target is `q_d[k] = q[k] + 0.2 * normalize(v_action[k])` from that
same tick. The station observation tick must advance by one across reset,
alignment and replay; a mismatch aborts. The recorded `tick` column stays
sequential 0..n-1.

**Columns.** The full v1 schema is reused. Populated: `tick`, `phase`,
`t_loop_ns` (client monotonic before the send), `q`, `dq`, `q_d`, `v_action`,
`t_state_ns` (station `t_capture_ns`), `t_send_start_ns`, `t_send_end_ns`,
`command_ok` (true), `error_code` (0), `gripper` (commanded). Omitted:
`tau_*`, `latency_ms` — the frozen wire contract exposes no torques. Torque
parity is therefore not claimed by M2; the report states it is unavailable.

**Abort.** A client exception, a station error, a tick mismatch, or a
non-finite observation ends the session: the partial recording is saved with
`aborted: true` and the reason, and the CLI exits nonzero. An alignment
failure aborts with zero recorded rows and the reason names `align`. A completed session
has `n_ticks == len(reference)`.

**Metadata.** `mode: "replay-neodroid"`, `reference` (path, sha256, n_ticks,
mode, created_at), `station` (host, port), `rate_hz`, `notes`,
`align` (enabled, target q, tolerance, max ticks, ticks used, initial/final
error), `n_ticks_planned`, `n_ticks_completed`, `aborted`, `abort_reason`,
`late_actions`, `created_at`, `environment` (python/numpy/platform). The
driver is imported lazily around `threepio`, so the toolkit still imports
without a client installed.

---

## Comparator additions

`polyref-compare` keeps its current report and adds:

```text
--skip N          drop the first N ticks (startup transient) from divergence,
                  target, timing-rate and criteria; the runbook uses 2
--criteria PATH   optional JSON overriding the default thresholds
```

New modules: `polyref/compare/criteria.py` (defaults, loading, evaluation) and
a `verdict` section in the JSON/markdown report:

```json
{"pass": true, "checks": {"max_abs_q": {"ok": true, "value": 0.011, "threshold": 0.02}, "...": {}}, "thresholds": {...}}
```

Default M2 criteria (v1; configurable, expected to be tuned after the first
real A/B):

| key | threshold | meaning |
|---|---|---|
| `max_abs_q_rad` | 0.02 | worst per-joint position divergence |
| `rms_q_rad` | 0.005 | overall RMS position divergence |
| `max_abs_qd_rad` | 0.02 | worst reconstructed-target divergence |
| `rate_tolerance_hz` | 0.2 | steady achieved rate vs 15 Hz, both sides |
| `max_late_actions` | 0 | station late-action warnings in the replay |
| `require_no_abort` | true | both sessions completed |

Torque checks are absent when the neodroid recording has no torque columns.

---

## Runbook (bb8)

Preconditions: e-stop in hand, workspace clear, FCI active, Desk load 1.1 kg,
no other FCI client, `artoo --config artoo.toml` running. The replay starts
with a reset; each stream is one short session (10–20 s).

One environment is enough on `bb8`: the neodroid venv has `threepio` and
numpy, and `polyref` is pure Python. Run from the validation repo with
`PYTHONPATH` pointing at it:

```bash
cd /home/andy/polymetis-reference
export PYTHONPATH=/home/andy/polymetis-reference
PY=/home/andy/neodroid/.venv/bin/python

$PY -m polyref.neo_record --ref reference_recordings/poly_hold.npz \
  --host 127.0.0.1 --port 50051 --out ab/neo_hold --yes \
  --notes "M2 replay; payload 1.1 kg; franky 2.1.0+libfranka.0.9.2"

$PY -m polyref.compare.cli --ref reference_recordings/poly_hold.npz \
  --new ab/neo_hold.npz --out ab/hold --skip 2
```

Repeat for `poly_smooth` and `poly_step` (hold first, then smooth, then step).
Send back `ab/*.json` and `ab/*.md` (and the recordings) for the M2 decision.

---

## Work packages

| package | owner | files |
|---|---|---|
| W1 replay driver | `m2-record` branch | `polyref/neo_record.py`, `polyref/tests/test_neo_record.py` |
| W2 criteria/alignment | `m2-compare` branch | `polyref/compare/{criteria,stats,cli,report}.py`, `polyref/recording.py`, `polyref/tests/test_{compare,criteria,recording}.py` |
| design/runbook/integration | lead | `neodroid/docs/m2.md`, `validation/polymetis_reference/AB_RUNBOOK.md`, merge + fake E2E |

**Acceptance.** Dev machine: toolkit tests green; fake-station replay of the
three reference recordings produces recordings and reports (verdict may fail by
design: the fake plant is not the real arm). `bb8`: three completed, non-aborted
replays and comparator verdicts for the M2 go/no-go.

---

## M2.2 start-pose alignment, final method (2026-12-03, after the hardware probe)

The M2.1 preposition by velocity actions **cannot work on this arm**: with the
reference start only 0.013–0.031 rad away, the joint-impedance controller sits
inside its stiction deadband, so 60 preposition ticks left the error unchanged
(a 0.5 action moves the arm fine). The reference `q[0]` is the residual of
Polymetis' *position* reset, not a torque-controller equilibrium.

Final method: the station's reset pose is **configurable and executed in
position mode** (the same `JointMotion` reset as M1, which lands within
~0.0005 rad):

- station: `artoo --config artoo.toml --reset-joints '<7-float JSON array>'`,
  or the optional `[robot] reset_joints = [...]` in `artoo.toml`;
- driver: `--no-align`;
- per stream, restart the station with that stream's `reference.q[0]` so the
  reset pose is correct, then reset → replay → compare with `--skip 2`.

Fake-station evidence: `poly_hold` replayed 150/150 ticks with
`--reset-joints <q0>` and `--no-align`; verdict **PASS**, absolute max
divergence **0.0003 rad**. This is the supported M2 procedure in
`AB_RUNBOOK.md`.

---

## M2.1 methodology fix (2026-12-03, after the first A/B run)

The first three replays completed with 0 aborts / 0 late actions, but the
absolute verdict was dominated by an initial-condition confound and a
target-reconstruction error. Two changes are frozen for the rerun:

1. **Start-pose alignment.** The Polymetis reset stops 0.016–0.030 rad short of
   `RESET_JOINTS`; franky's reset lands on it. After `reset()`, the driver
   prepositions to the reference recording's `q[0]` with a proportional
   velocity action (`v = clip((q_ref0 − q)/0.2, −1, 1)`) until
   `max|q − q_ref0| <= 0.005 rad` (default; `--align-tolerance`,
   `--max-align-ticks 60`, `--no-align` to disable). Failure to align aborts
   with the error in the metadata. The `align` block is recorded in the
   metadata (target q, tolerance, ticks used, initial/final error).
2. **Phase-correct recording.** Reference row `k` is the state **before**
   action `k` is sent; the driver now records the same phase: row `k` uses the
   observation produced by action `k−1` (row 0 uses the reset observation),
   records `q_d[k] = q[k] + 0.2 * normalize(v_action[k])` from the same tick,
   and sends action `k` immediately after row `k`. Action 0 is replayed too
   (previously skipped). Station ticks are validated to advance by one; the
   recorded `tick` column stays sequential.

3. **Comparator diagnostic.** The report gains a `relative_divergence` section
   (each trajectory compared after subtracting its own `q[skip]`), so the
   controller comparison can be read independently of the start pose. It is
   diagnostic only; the six absolute criteria and the verdict are unchanged
   for the rerun.

---

**Tooling status (2026-12-03, M2.1 merged; M2.2 reset pose added).** The
replay driver records phase-correctly; the station can reset in position mode
to a per-stream reference pose (`--reset-joints`); the comparator reports both
absolute and relative divergence. Toolkit: 119 tests green, ruff/mypy clean.

Dev-machine smoke with the M2.1 driver against the fake station: alignment
moved 0.0302 rad in 2 ticks to a 0.0036 rad residual, replayed 150/150 ticks,
and the `hold` verdict is **PASS** (absolute max divergence 0.0007 rad,
relative 0.0002). That validates the methodology end to end.

Remaining: rerun the three streams on `bb8` with the same commands (alignment
is automatic). Hold/step should now be clean; smooth is expected to carry the
small tracking-tightness difference caused by the reference's per-tick torque
safety filtering, which is what the M2 decision will weigh.
