# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

`benchmarker` — CLI that benchmarks local GGUF models on AMD-GPU (ROCm) Linux boxes using llama.cpp, finds the best settings per model, verifies long-context accuracy, and writes a llama-swap config. **Stdlib-only: zero runtime dependencies.** User docs: [README.md](README.md). Refactor history and module-dependency diagram: [docs/implementation-plan.md](docs/implementation-plan.md).

## Commands

Package manager is **uv** (`uv.lock` committed, `.python-version` pins 3.14; CI tests 3.11–3.14).

```bash
uv pip install -e .          # dev install (no extras; pytest comes from the uv dev group)
uv run pytest tests/ -q      # run tests (110 tests, all must pass, <1s)
uv run pytest tests/test_bench.py -v            # single file
uv run pytest tests/test_bench.py::test_name    # single test
uv build --wheel             # build dist/benchmarker-<ver>-py3-none-any.whl
python -m benchmarker doctor # smoke-test the CLI (needs llama.cpp + GPU at runtime)
python -m benchmarker --help # inspect CLI args without a GPU
```

Notes:

- There is **no `[project.optional-dependencies]`** — `.[dev]` does not exist. Dev deps live in `[dependency-groups] dev` in `pyproject.toml`.
- **Version bump workflow** — two files must be updated together, same value:
  1. `pyproject.toml` → `version = "X.Y.Z"`
  2. `src/benchmarker/config.py` → `VERSION = "X.Y.Z"`

## Common tasks

- **Add a model profile**: edit `config.py:PROFILES`; thresholds referenced by `decisions.py` (`speed_gate`, `acc_verdict`) and `config.profile_summary()` stay in sync via `required_hits`.
- **Change a decision rule**: `decisions.py` only — it is pure logic, no I/O. Update `tests/test_decisions.py` accordingly.
- **Change output formats**: `report.py` / `swap.py` / `io.py`; formats are part of the behavioural-equivalence contract (see below).

## Architecture

Entry: `src/benchmarker/cli.py:main()` (argparse) → `commands.py` (`cmd_*` handlers). `python -m benchmarker` and the `benchmarker` console script both land here.

Dependency direction (leaves → top): `config`, `utils`, `gguf`, `client`, `io`, `lock`, `progress`, `vision_test` → `gpu`, `server`, `bench`, `accuracy` → `decisions`, `report`, `swap` → `commands` → `cli`.

Key modules (each has a matching `tests/test_<name>.py`):

- `config.py` — `DEFAULTS`, `PROFILES` (strict/balanced/long), path resolution, `merge_config` (pure). Holds module globals `CONFIG`, `RESULTS`, `RUN_ID`.
- `decisions.py` — pure decision logic (`speed_gate`, `acc_verdict`, `recommend`); depends only on `config`.
- `bench.py` — `Fitter` binary search over GPU settings, `llama-bench` subprocess.
- `accuracy.py` — needle-in-haystack long-context test.
- `server.py` — spawns `llama-server` on a free port, health-polls, killpg on stop.
- `report.py`, `swap.py` — markdown report and llama-swap YAML output.

"Pure modules" (`decisions`, `accuracy` scoring, `config` merging, `gpu` parsers): deterministic, side-effect-free, testable without mocks.

## Conventions

- **Plain dicts everywhere** for config/models/states — no dataclasses. Only structured type: `decisions.Final` (namedtuple).
- **No type hints** in source or tests; no ruff/mypy/linter configured. Don't introduce formatting or lint tooling as part of a change.
- Validation failures use **`sys.exit`** (`check_config`, `Lock`, `utils.api_key`) — tests assert `SystemExit`.
- API key: read from env (`LLAMA_SWAP_API_KEY` / `cfg["key_env"]`) first, then `key_file`. Never hardcode keys.
- This codebase is a **behavioural-equivalence refactor** of the (now deleted) `llmbench.py` monolith: all CLI interfaces, decision logic, and output formats must remain backwards-compatible with the original behaviour. CLI args/output, decision rules, `results/` file formats (CSVs, `progress.json`), exit codes, and global lifecycles must stay identical.

## Pitfalls

- **`lock.py` defines its own `RESULTS`** (hardcoded `../../results` from the module file) instead of importing `config.RESULTS` — it ignores `--results` / `BENCHMARKER_RESULTS`. This is intentional; don't "fix" it without checking behaviour first. To redirect the lock file in tests, patch `benchmarker.lock.RESULTS`.
- **Module-level mutable globals** (`CONFIG`, `RESULTS`, `RUN_ID`, `server.ACTIVE_SERVERS`, `progress.PROGRESS`) are rebound by `cli.main()`. In tests, patch the global in the module that _uses_
- **`lock.py` defines its own `RESULTS`** (hardcoded `../../results` from the module file) instead of importing `config.RESULTS` — it ignores `--results` / `BENCHMARKER_RESULTS`. This is intentional; don't "fix" it without checking behaviour first. To redirect the lock file in tests, patch `benchmarker.lock.RESULTS`.
- **Module-level mutable globals** (`CONFIG`, `RESULTS`, `RUN_ID`, `server.ACTIVE_SERVERS`, `progress.PROGRESS`) are rebound by `cli.main()`. In tests, patch the global in the module that _uses_ it (e.g. `patch("benchmarker.io.RESULTS", ...)`), not just `config.RESULTS` — an import like `from config import RESULTS` binds the value at import time.
- **Circular-import workarounds are intentional** and must not be cleaned up: `config.profile_summary` inlines `required_hits` (to avoid importing `accuracy`), `progress.py` uses `from benchmarker import config`, and `swap`/`report` do in-function imports.
- **`gpu.py` is Linux-only** (`/sys/class/drm`, `/proc/meminfo`, `hipconfig`). Dev machines may be macOS — only its pure parsers (e.g. `parse_devices`) are testable off-Linux. Full end-to-end runs require a Linux box with an AMD GPU. Dev machines may be macOS — only its pure parsers (e.g. `parse_devices`) are testable off-Linux.
- `results/` contains committed sample data and `dist/` may hold a stale wheel — don't treat them as live outputs.
- The old root-level `llmbench.py` monolith is **deleted** (extracted into this package). Don't reference it as active code.

## Tests

- pytest, 110 tests in 15 files under `tests/` (config in `pyproject.toml`). `tests/conftest.py` only fixes `sys.path`; fixtures are local per file.
- **No test may touch the network or spawn real llama.cpp.** Subprocess calls are mocked (`MagicMock` with fake JSONL `.stdout`), HTTP is mocked by patching `benchmarker.client.urllib.request.urlopen`, FS tests use `tmp_path`.
- Pure-logic modules (`decisions`, `accuracy` scoring, `config` merging, `gpu` parsers) are tested without mocks.
- The whole suite runs in <1s — keep it that way; never add real subprocess/HTTP/sleep-based tests.

## Agent skills

### Issue tracker

Issues live in GitHub Issues (`veeqtor/benchmarker`); `gh` CLI when installed, GitHub MCP tools meanwhile. See `docs/agents/issue-tracker.md`.

### Triage labels

Defaults except both AFK/human "ready" roles map to the single label `ready-for-development`. See `docs/agents/triage-labels.md`.

### Domain docs

Single-context: `GLOSSARY.md` at the repo root, ADRs in `docs/adr/`. See `docs/agents/domain.md`.
