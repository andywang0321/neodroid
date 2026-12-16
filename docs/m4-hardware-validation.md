# M4 lifecycle: hardware validation runbook (bb8)

Closes the **W6 hardware checklist** in [`docs/lifecycle.md`](lifecycle.md).
Budget: ~25–30 minutes. One person at the arm, e-stop within reach.

- **S** = `bb8` shell: `ssh andy@10.42.0.1` — the station (`artoo`). Keep this
  shell open; `stop_station` uses `wait` on the child it started.
- **C** = `chopper` shell: `ssh andy@10.42.0.2`, `cd ~/m3_policy` — the
  `threepio` client. The policy server is **not** needed; nothing here runs a
  policy.
- Code: `neodroid` `main` (`c04953c`), `threepio` in `~/m3_policy/.venv`.
- Preconditions: Desk **FCI** active, e-stop released, Robotiq powered, both
  ZEDs on `bb8`; no other `artoo` or client running. The `[server] cadence`
  setting does not matter for these tests; leave it as it is.

The production `~/neodroid/artoo.toml` is **not edited**. All tests use
`artoo.m4.toml`, generated from it, and logs in `/tmp/artoo-m4.log`.

---

## 0. Prepare

### S — helpers, test config, stop any old station

```bash
cd ~/neodroid
pkill -TERM -f 'artoo --config' 2>/dev/null || true
sleep 1
pgrep -af 'artoo --config' || echo "no artoo running"

cp artoo.toml artoo.toml.m4-backup
.venv/bin/python - <<'PY'
from pathlib import Path
import re
src = Path("artoo.toml").read_text()
src = re.sub(r"(?ms)^\[lifecycle\].*?(?=^\[|\Z)", "", src)
Path("artoo.m4.toml").write_text(src.rstrip() + "\n\n[lifecycle]\nwarm_on_boot = true\nidle_grace_s = 300.0\nconnect_timeout_s = 60.0\n")
print("wrote artoo.m4.toml; production artoo.toml untouched")
PY
grep -nE '^\[server\]|^cadence|^\[lifecycle\]|^warm_on_boot|^idle_grace_s|^connect_timeout' artoo.m4.toml

cat > /tmp/m4-helpers.sh <<'SH'
start_config() {
  cd /home/andy/neodroid || return 1
  : > /tmp/artoo-m4.log
  .venv/bin/artoo --config "$1" >> /tmp/artoo-m4.log 2>&1 &
  echo $! > /tmp/artoo-m4.pid
  echo "artoo pid $(cat /tmp/artoo-m4.pid) config $1"
}
start_station() { start_config artoo.m4.toml; }
stop_station() {
  local pid; pid=$(cat /tmp/artoo-m4.pid)
  kill -TERM "$pid" 2>/dev/null || true
  wait "$pid"; echo "artoo exit=$?"
}
set_lifecycle() {
  sed -i -E "s/^warm_on_boot = .*/warm_on_boot = $1/; s/^idle_grace_s = .*/idle_grace_s = $2/" /home/andy/neodroid/artoo.m4.toml
  grep -E '^(warm_on_boot|idle_grace_s)' /home/andy/neodroid/artoo.m4.toml
}
wait_port() {
  for _ in $(seq 1 100); do ss -ltn 2>/dev/null | grep -q ':9090' && return 0; sleep 0.05; done
  echo "port 9090 did not open"; return 1
}
SH
source /tmp/m4-helpers.sh
```

### C — check the client

```bash
cd ~/m3_policy
.venv/bin/python -c "import threepio; print('threepio', threepio.__version__)"
```

If `threepio` is missing, stop here: the client wheel must be installed in
`~/m3_policy/.venv` before the lifecycle tests can run.

---

## 1. Cold start, cold client, warm reconnect, second client, ACTIVE SIGTERM

This is one station process with `warm_on_boot = true`, `idle_grace_s = 300`.

### S — time the listener, start the station

```bash
set_lifecycle true 300
t0=$(date +%s%N)
start_station
wait_port
t1=$(date +%s%N)
echo "listener up in $(( (t1 - t0) / 1000000 )) ms"
```

Record the port time. Now run the cold client **C** while the station is still
warming (or already ready; `last_warm_s` is the authoritative cold-warm time):

### C — cold client reset

```bash
.venv/bin/python - <<'PY'
import time
from threepio import Robot
t0 = time.monotonic()
with Robot(host="10.42.0.1", port=9090) as r:
    state = r.wait_ready(timeout_s=30)
    t1 = time.monotonic()
    s = r.spec().get("lifecycle", {})
    t2 = time.monotonic(); obs = r.reset(); t3 = time.monotonic()
    print("wait_ready:", state, f"{t1-t0:.2f}s; state={s.get('state')} warm_count={s.get('warm_count')} last_warm_s={s.get('last_warm_s')}")
    print("cold reset:", f"{t3-t2:.2f}s; tick={obs['neodroid/tick']} wrist={obs['observation/wrist_image_left'].shape} ext={obs['observation/exterior_image_1_left'].shape}")
    print("after reset:", r.spec().get("lifecycle"))
PY
```

Record: state, `last_warm_s`, cold reset time, tick (must be 0), the two image
shapes (both `(180, 320, 3)`), `warm_count` (must be 1). The listener port
should have been up well before the warm finished.

### C — warm reconnect (immediately, inside the 300 s grace)

```bash
.venv/bin/python - <<'PY'
import time
from threepio import Robot
t0 = time.monotonic()
with Robot(host="10.42.0.1", port=9090) as r:
    state = r.wait_ready(timeout_s=10); t1 = time.monotonic()
    s = r.spec().get("lifecycle", {})
    obs = r.reset(); t2 = time.monotonic()
    print("wait_ready:", state, f"{t1-t0:.2f}s; state={s.get('state')} warm_count={s.get('warm_count')}")
    print("warm reset:", f"{t2-t1:.2f}s; tick={obs['neodroid/tick']}")
    print("after reset:", r.spec().get("lifecycle"))
PY
```

Record: `wait_ready` was `idle`, `warm_count` unchanged (still 1), reset time
(target ≤ 2 s), tick 0.

### C — second client while the first is active

```bash
.venv/bin/python - <<'PY'
from threepio import Robot, SessionBusy
with Robot(host="10.42.0.1", port=9090) as a:
    a.wait_ready(timeout_s=10); a.reset(); a.step([0.0] * 8)
    try:
        b = Robot(host="10.42.0.1", port=9090)
    except SessionBusy as e:
        print("second client -> SessionBusy:", e)
    else:
        b.close(); print("FAIL: second client connected")
PY
```

Record: `SessionBusy`; the first client still works, then closes and the
station returns to idle.

### C — ACTIVE SIGTERM (client holds the session)

```bash
.venv/bin/python - <<'PY'
import time
from threepio import Robot, ThreepioError
with Robot(host="10.42.0.1", port=9090) as r:
    r.wait_ready(timeout_s=10); r.reset(); r.step([0.0] * 8)
    print("ACTIVE: run 'sleep 2; stop_station' on S now (client sleeps 10 s)", flush=True)
    try:
        time.sleep(10); r.step([0.0] * 8); print("FAIL: station still answering")
    except ThreepioError as e:
        print("client saw:", type(e).__name__, str(e)[:100])
PY
```

Run it, then **within 10 s on S**:

```bash
sleep 2; stop_station
```

Record: `artoo exit=0`, the client saw a disconnect, and after the stop:

```bash
pgrep -af 'artoo --config' || echo "no artoo"
ss -ltn | grep ':9090' || echo "port 9090 closed"
ss -tn | grep '172.16.0.2:1337' || echo "FCI connection closed (443 is the arm web, not FCI)"
```

---

## 2. Idle close (short grace), BOOT and WARMING SIGTERM

### S — start with `idle_grace_s = 10`

```bash
set_lifecycle true 10
start_station
wait_port
```

### C — one session, then wait out the grace

```bash
.venv/bin/python - <<'PY'
import time
from threepio import Robot
with Robot(host="10.42.0.1", port=9090) as r:
    r.wait_ready(timeout_s=30); r.reset(); r.step([0.0] * 8)
print("session closed; waiting 13 s (idle_grace_s=10) ...", flush=True)
time.sleep(13)
print("grace elapsed; do NOT connect yet — check S for the released arm/cameras")
PY
```

After the 13 s, on **S** (before any client connects):

```bash
PID=$(cat /tmp/artoo-m4.pid)
pgrep -af artoo | grep "$PID" && echo "artoo still up"
ss -tn | grep '172.16.0.2:1337' || echo "FCI connection closed after grace (443 is the arm web, not FCI)"
ls -l "/proc/$PID/fd" | grep -c 'bus/usb' || true
```

Record: the arm/FCI connection is gone, USB camera fds dropped, the process is
still alive. Now the first post-grace `spec` on **C** — a client connection in
BOOT immediately starts a new warm, so expect `warming` (or `ready`), not
`boot`, with `close_count = 1`:

```bash
.venv/bin/python - <<'PY'
from threepio import Robot
with Robot(host="10.42.0.1", port=9090) as r:
    s = r.spec().get("lifecycle", {})
    print("first post-grace spec:", s)
    print("closed once:", s.get("close_count") == 1, "state:", s.get("state"))
PY
```

The idle close itself is the `close_count = 1` plus the released arm/cameras
observed on S before the connection; `boot` is not wire-readable without
triggering the warm (the handshake's `try_reserve` starts it). Record that.

### C — a session after the idle close, then IDLE SIGTERM on S

```bash
.venv/bin/python - <<'PY'
import time
from threepio import Robot, SessionBusy
time.sleep(1)  # a just-closed client releases its slot asynchronously
for attempt in (1, 2):
    try:
        with Robot(host="10.42.0.1", port=9090) as r:
            obs = r.reset()   # waits for the warm triggered from BOOT
            r.step([0.0] * 8)
        break
    except SessionBusy:
        if attempt == 2:
            raise
        time.sleep(1)
print("session closed -> idle; run stop_station on S within 10 s")
PY
```

If the first attempt raises `SessionBusy`, the previous (spec-only) client's
close is still being processed; the one-second retry is expected to succeed.

Immediately on **S**:

```bash
stop_station
```

Record: `artoo exit=0` (IDLE SIGTERM).

### S — BOOT SIGTERM (`warm_on_boot = false`, **no client**)

```bash
set_lifecycle false 300
start_station
wait_port
sleep 1
stop_station
```

Record: `artoo exit=0`; do not connect a client (a client handshake in BOOT
would start the warm).

### S — WARMING SIGTERM

```bash
set_lifecycle true 300
start_station
sleep 0.5
stop_station
```

Record: `artoo exit=0`; the warm takes seconds, so at 0.5 s the station is in
WARMING.

Also check after each stop: `pgrep -af 'artoo --config'` empty, port 9090
closed, no `172.16.0.2:1337` FCI connection. The arm's `172.16.0.2:443`
connections are its web/telemetry and stay while the arm is powered; they are
not the control connection.

---

## 3. Fault + retry (Robotiq unplug)

### S — start warm, then unplug the Robotiq USB serial

```bash
set_lifecycle true 300
start_station
wait_port
```

Then on **C** wait for the warm to finish:

```bash
.venv/bin/python - <<'PY'
from threepio import Robot
with Robot(host="10.42.0.1", port=9090) as r:
    print("warm:", r.wait_ready(timeout_s=30), "|", r.spec().get("lifecycle", {}).get("state"))
PY
```

Now **unplug the Robotiq USB serial** on `bb8`; leave the arm powered.

### C — the next client gets `hardware_fault`; the process stays up

```bash
.venv/bin/python - <<'PY'
from threepio import Robot, StationError
r = Robot(host="10.42.0.1", port=9090)
try:
    print("wait_ready:", r.wait_ready(timeout_s=10))
    r.reset()
    print("FAIL: reset succeeded with the gripper unplugged")
except StationError as e:
    print("got StationError:", e.code, "recoverable:", e.recoverable, "|", e.message[:120])
finally:
    r.close()
PY
.venv/bin/python - <<'PY'
import time
from threepio import Robot
time.sleep(1)  # let the manager finish closing the faulted session
with Robot(host="10.42.0.1", port=9090) as r:
    print("lifecycle:", r.spec().get("lifecycle"))
PY
```

Record: `hardware_fault` with `recoverable=True`; the spec state `fault` and
`last_error`; on **S** `pgrep -af 'artoo --config'` still shows the same PID.
Do not restart `artoo`. A spec taken in the first instant after the error can
still read `active` while the manager finishes the fault; `last_error` is
already `session hardware fault`, and the retry below confirms the fault path.

### Re-plug the Robotiq serial, wait 2 s, then C: the retry (no `wait_ready`)

```bash
.venv/bin/python - <<'PY'
import time
from threepio import Robot, StationError
t0 = time.monotonic()
with Robot(host="10.42.0.1", port=9090) as r:
    try:
        obs = r.reset()   # from FAULT this triggers the retry warm
        print("recovered in", round(time.monotonic() - t0, 2), "s; tick", obs["neodroid/tick"])
        print("lifecycle:", r.spec().get("lifecycle"))
    except StationError as e:
        print("retry failed:", e.code, e.message[:120])
PY
```

Record: reset succeeds; `warm_count` incremented by 1; the arm is back; the
same `artoo` PID. Do not call `wait_ready` first: from FAULT it raises and does
not trigger the retry; `reset()` is what acquires the station.

---

## 4. Arm power-cycle

The station is warm/idle after the retry. Power-cycle the arm following the
lab's normal procedure; wait for it to boot, enable **FCI** in Desk, release the
e-stop. Do not restart `artoo`.

### C — probe; if it reports `hardware_fault`, probe again

```bash
.venv/bin/python - <<'PY'
from threepio import Robot, StationError
for attempt in (1, 2):
    with Robot(host="10.42.0.1", port=9090) as r:
        try:
            obs = r.reset()
            print(f"attempt {attempt}: reset ok; tick {obs['neodroid/tick']}")
            print("lifecycle:", r.spec().get("lifecycle"))
            break
        except StationError as e:
            # the session is closed after a hardware_fault; read spec on a new one
            print(f"attempt {attempt}: {e.code} recoverable={e.recoverable} | {e.message[:100]}")
with Robot(host="10.42.0.1", port=9090) as r:
    print("lifecycle now:", r.spec().get("lifecycle"))
PY
```

Record: the same `artoo` PID and process throughout; either the first probe
recovers or the first gets `hardware_fault` and the second recovers;
`warm_count` increments; no `artoo` restart.

If the first post-power-cycle `move_to` (reset or park) hits a libfranka reflex
(`reflex: move_to failed ... joint_motion_generator_acceleration_discontinuity`),
the station goes to FAULT and stays up; `wait_ready` raises from FAULT, while a
client `reset()` retries. This was observed once after the arm power-cycle in
the 2026-12-16 run and is recorded in [`docs/lifecycle.md`](lifecycle.md).

---

## 5. Twenty-cycle soak

The station is already warm from the previous section (`idle_grace_s = 300`).
Record the counters and process resources on **S**:

```bash
PID=$(cat /tmp/artoo-m4.pid)
echo "pid $PID"; ps -o rss= -p "$PID"; ls "/proc/$PID/fd" | wc -l; ls "/proc/$PID/task" | wc -l
```

### C — 20 × connect → wait_ready → reset → 3 steps → close

```bash
.venv/bin/python - <<'PY'
import time
from threepio import Robot
t0 = time.monotonic()
with Robot(host="10.42.0.1", port=9090) as r:
    print("before:", r.spec().get("lifecycle"))
for i in range(20):
    with Robot(host="10.42.0.1", port=9090) as r:
        obs = r.reset()   # waits for a warm; from FAULT this retries
        for _ in range(3):
            obs = r.step([0.0] * 8)
    print(f"cycle {i+1}/20  tick {obs['neodroid/tick']}", flush=True)
time.sleep(1)  # let the last close/park finish before the after spec
with Robot(host="10.42.0.1", port=9090) as r:
    print("after:", r.spec().get("lifecycle"))
print("20 cycles in", round(time.monotonic() - t0, 1), "s")
PY
```

Do not call `wait_ready` in this loop: from FAULT it raises and does not
trigger the retry; `reset()` waits for the warm and retries from FAULT. (The
first attempt after the arm power-cycle hit a one-off park reflex; the first
`reset()` here retries it.)

Then on **S**:

```bash
PID=$(cat /tmp/artoo-m4.pid)
ps -o rss= -p "$PID"; ls "/proc/$PID/fd" | wc -l; ls "/proc/$PID/task" | wc -l
top -b -n 1 -p "$PID" | tail -3
stop_station
```

Record the **before/after deltas** from the two spec lines: `warm_count` +0,
`close_count` +0, `park_count` +20 (this process may already show more than one
warm/close from the fault and power-cycle phases; compare with its `before`
line, not with 1), RSS/fd/thread count before vs after, and the idle CPU
snapshot. The immediate after spec can show `state: active` and `park_count`
one short because the last close/park is still finishing; the `time.sleep(1)`
above lets it settle (the next `before` shows the full +20). (The
`before`/`after` spec lines are taken on C while the station is IDLE; a client
connection in IDLE/READY does not re-warm.) If the grace expired during the
soak, `warm_count` would increment — with `idle_grace_s = 300` and quick cycles
it should not.

---

## 6. Config compatibility

### S — old config (no `[lifecycle]`): defaults must serve

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import re
src = re.sub(r"(?ms)^\[lifecycle\].*?(?=^\[|\Z)", "", Path("artoo.toml").read_text())
Path("artoo.m4-old.toml").write_text(src.rstrip() + "\n")
print("wrote artoo.m4-old.toml")
PY
start_config artoo.m4-old.toml
wait_port
```

On **C**:

```bash
.venv/bin/python - <<'PY'
from threepio import Robot
with Robot(host="10.42.0.1", port=9090) as r:
    state = r.wait_ready(timeout_s=30)
    print("old config, no [lifecycle]:", state, r.spec().get("lifecycle"))
PY
```

Record: `state=ready` (defaults: warm on boot, grace 300 s, connect timeout
60 s); on **S** `stop_station` → `artoo exit=0`.

### S — invalid lifecycle: must be rejected before listening

```bash
.venv/bin/python - <<'PY'
from pathlib import Path
import re
src = re.sub(r"(?ms)^\[lifecycle\].*?(?=^\[|\Z)", "", Path("artoo.toml").read_text())
Path("artoo.m4-bad.toml").write_text(src.rstrip() + "\n\n[lifecycle]\nidle_grace_s = -1\nnope = 1\n")
PY
.venv/bin/artoo --config artoo.m4-bad.toml; echo "exit=$?"
ss -ltn | grep ':9090' || echo "not listening (correct)"
```

Record: nonzero exit (2), messages naming `lifecycle.idle_grace_s` and
`unknown key lifecycle.nope`, no listener.

---

## 7. Record and close out

Fill the measured column; send the filled table back so the docs can be
updated (`docs/lifecycle.md` expected-timings table and `docs/m4.md` W6/status).

| item | target | measured |
|---|---|---|
| listener up → port accepts | < 0.5 s | |
| cold warm (`last_warm_s`) | ≤ 15 s | |
| warm reconnect → reset return | ≤ 2 s; `warm_count` unchanged | |
| cold reset observation | tick 0; two `(180,320,3)` images | |
| idle close (10 s test) | `close_count` 1; arm/USB released; next spec shows warming/ready | |
| close after grace | ≤ 5 s | |
| idle CPU while warm | record | |
| second client | `SessionBusy` | |
| fault + retry | `hardware_fault` recoverable; process alive; retry succeeds; `warm_count` +1 | |
| SIGTERM BOOT / WARMING / READY / ACTIVE / IDLE | exit 0 each; no artoo; port closed | |
| 20-cycle soak | `warm_count` unchanged, `close_count` 0, `park_count` +20; RSS/fd before/after | |
| arm power-cycle | retries/recovers without restart; same PID; `warm_count` +1 | |
| config compatibility | old config serves; invalid exits 2, no listener | |

Cleanup on **S** (after the last `stop_station`):

```bash
pgrep -af 'artoo --config' || echo "no artoo running"
rm -f artoo.m4-old.toml artoo.m4-bad.toml
# keep artoo.m4.toml, artoo.toml.m4-backup and /tmp/artoo-m4.log as evidence
# production artoo.toml is unchanged
```

Do not delete `artoo.toml.m4-backup` until the session is written up.
