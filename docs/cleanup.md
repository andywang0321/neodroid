# Cleanup after M3

M3 is complete. Keep the source evidence and the station install; remove only
throwaway containers, images, caches, and one-off run directories. Do not delete
`bb8`'s `artoo.toml`, the ZED/franky install, or the archived M2/M3 evidence
before the M4 work starts.

## Keep

- `~/neodroid` and `~/m3_policy` on `bb8` — source, bridge, runbooks, pinned
  `uv.lock`.
- `bb8`'s `artoo.toml`, franky/ZED SDK, and the `/dev/robotiq`/serial setup.
- `chopper`'s `/home/andy/openpi` and the policy server environment.
- `validation/polymetis_reference/archive/` — M2a/M2B captures and reports.
- The `neodroid` git history and the `m3_policy` `droid_remote/` bridge.

## Local development machines

```bash
# from the workspace root
rm -rf m3_policy/runs m3_policy/videos
find neodroid m3_policy validation -type d -name __pycache__ -prune -exec rm -rf {} +
rm -rf neodroid/.mypy_cache neodroid/.ruff_cache
rm -rf m3_policy/.mypy_cache m3_policy/.ruff_cache
rm -rf validation/polymetis_reference/.mypy_cache validation/polymetis_reference/.ruff_cache
```

Keep each `.venv` unless you plan to recreate it with `uv sync`; deleting it
only saves local disk.

Merged branches can be removed:

```bash
git -C neodroid branch -d m3-gripper
git -C m3_policy branch -d m3-policy
```

## `bb8`

Inspect before removing anything:

```bash
docker ps -a
docker images
docker system df
```

M3-era containers (names may vary):

```bash
docker stop droid-nuc droid-client droid_ref 2>/dev/null || true
docker rm -f droid-nuc droid-client droid_ref \
  droid-standard-client-laptop_setup-1 droid-standard-setup_nuc-1 2>/dev/null || true
```

The DROID images are large. Remove them only if you do not need to rerun the
official baseline; the bridge and evidence remain in `m3_policy`:

```bash
docker rmi droid-standard-client:panda droid-standard-client:policy-b88be1b \
  droid-standard-nuc:panda droid-standard-nuc:bootstrap droid_reference:latest
```

Then reclaim only dangling layers, so other projects' stopped containers are
not removed:

```bash
docker image prune -f
docker builder prune -f
```

Do **not** remove `r2d2-droid`/`beyond-pick` automatically; they belong to other
projects. Check them first.

One-off files on `bb8`:

```bash
rm -rf /home/andy/droid_remote
rm -rf /home/andy/m3_policy/runs /home/andy/m3_policy/videos
find /home/andy/neodroid /home/andy/m3_policy \
  -type d -name __pycache__ -prune -exec rm -rf {} +
rm -f /tmp/frame.npz
```

Keep `/home/andy/neodroid/.venv` and `/home/andy/m3_policy/.venv` unless you
want to recreate them. `artoo` needs the neodroid venv; the bridge can then be
restarted with the installed `artoo` package.

## `chopper`

Stop and remove the DROID client container; keep the openpi environment:

```bash
docker stop droid-client 2>/dev/null || true
docker rm -f droid-client 2>/dev/null || true
docker rmi droid-standard-client:panda 2>/dev/null || true
docker image prune -f
docker builder prune -f
```

Remove the temporary client files:

```bash
rm -rf /home/andy/droid_remote
```

Keep `/home/andy/openpi`, its Python environment, and the policy-server setup.
Stop `serve_policy.py` when it is not in use; it holds GPU memory.

## Validation data

The M2a/M2B runbooks and captures moved to
`validation/polymetis_reference/archive/`. The `archive/m2b/ab/` and
`archive/m2b/reference_recordings/` directories are git-ignored but should be
kept if you want to reproduce the M2 reports. They can be deleted after the M4
report cites them.

## Final check

```bash
git -C neodroid status --short
git -C m3_policy status --short
git -C validation/polymetis_reference status --short
docker ps -a
df -h /var/lib/docker
```

Repos should be clean apart from intentional uncommitted work; stale containers
should be gone; M3 evidence documents should still be present.
