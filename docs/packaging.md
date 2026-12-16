# Packaging and installation

## The public surface is one package

The repo is a **uv workspace with three members**, but only one of them is
meant to be installed by a user:

| distribution | import | who installs it | dependencies |
|---|---|---|---|
| `neodroid-threepio` | `threepio` | researchers running policies | `neodroid-protocol`, `numpy`, `websocket-client` |
| `neodroid-artoo` | `artoo` | **nobody, directly**: it is installed on the station host from the repo | `neodroid-protocol`, `numpy`, `websockets`, plus the hardware SDKs installed by hand |
| `neodroid-protocol` | `neodroid_protocol` | nobody, directly: pulled by both of the above | stdlib only |

### Install matrix

| you are | run | get |
|---|---|---|
| writing a policy | `uv add neodroid-threepio` (or `pip install neodroid-threepio`) | client only: numpy, a WebSocket client, and the stdlib-only protocol |
| running a station | follow [`hardware-deploy.md`](hardware-deploy.md) on `bb8`. Do **not** `pip install neodroid-artoo` | the station with its pinned hardware stack |
| developing this repo | `git clone`, `uv sync --group dev` | all three members + dev tools |

Verified [V] by installing the built client wheel into a clean venv:

```
+ neodroid-protocol==0.1.0
+ neodroid-threepio==0.1.0
+ numpy==2.5.5
+ websocket-client==1.9.2
artoo installed: False      websockets installed: False
```

## Why not an umbrella package or optional dependencies?

- **`uv add neodroid` is wrong and must stay wrong.** The name `neodroid` on
  PyPI belongs to an unrelated project (SINTEF's NeoDroid Unity framework).
  The workspace root is therefore a **virtual project**: it has no
  `[project]` table, is not installable, and `uv build` at the root fails.
- **Extras are for optional features of one package, not for a second
  package on a different platform.** The station needs a specific
  libfranka/franky wheel and the ZED SDK; the client must never pull those.
  An `neodroid[client]` / `neodroid[station]` split would put both dependency
  graphs in one metadata file and one import namespace, and would need a
  fourth distribution just to redirect.
- **`neodroid-artoo` is not published.** Publishing it would imply
  `pip install neodroid-artoo` works on an ordinary machine. It does not;
  it needs the hardware stack. The supported deployment is the host install in
  [`hardware-deploy.md`](hardware-deploy.md).
- `neodroid-protocol` is a real distribution rather than vendored code in
  both packages, because duplicating the contract is exactly how the old
  `n-droids` protocol drifted between `r2d2` and `c3po`.

## Versioning

- All three packages are released with the **same version** (currently
  `0.1.0`), even though their code changes independently.
- `threepio` and `artoo` depend on `neodroid-protocol~=0.1.0`, so a client
  install cannot silently pick up a protocol release with different
  semantics. Bump the pin in both pyprojects when the protocol version moves.
- The **wire** compatibility is separate: `api_version` (`1.0`) is checked by
  the station at handshake and by the client on `welcome`. A package-version
  mismatch inside one wire major is a soft error; a wire-major mismatch is a
  hard error.

## Release checklist

```bash
# 1. bump the version in all three package pyprojects, and the protocol pin
#    in artoo/threepio (a release script should do this; keep them equal)
# 2. refresh the lock and prove the tree
uv lock && ./scripts/check.sh
# 3. build only the distributables (never the root)
uv build --all-packages --out-dir dist
# 4. inspect what users will actually pull
unzip -p dist/neodroid_threepio-*.whl '*/METADATA' | grep -E '^(Name|Requires-Dist)'
# 5. prove a clean client install
uv venv /tmp/client-check && uv pip install --python /tmp/client-check/bin/python \
  --find-links dist --no-index neodroid-threepio 2>/dev/null || \
uv pip install --python /tmp/client-check/bin/python --find-links dist neodroid-threepio
/tmp/client-check/bin/python -c "import threepio; print(threepio.__version__)"
# 6. publish the client and the protocol only; never artoo, never the root
uv publish dist/neodroid_threepio-* dist/neodroid_protocol-*
```

Do not publish `neodroid-artoo`; deploy it on the station host instead.
