# `scripts/`

Helper scripts for Novomodelo, grouped by role.

- **`ci/`** — quality gates and the advisory report. Run in CI
  (`.github/workflows/ci.yml`), and some also from the `pre-commit` hook and from
  Rust integration tests. The shell gates locate the repo root from their own
  path, so they run from anywhere; the Python gates default to the current
  directory (pass `--root` to override).
- **`gen/`** — generators for release/build artifacts.
- **`rebrand/`** — the fork's rename tool. `rebrand.py paths|tokens|check`
  moves paths, rewrites contents and guards against leftovers, all driven by
  the one name map `map.toml`; `test_rebrand.py` covers it.
- **`migrate/`** — one-time deck migrations. `boundary_conditions.py DECK_DIR [DECK_DIR ...]`
  migrates a legacy deck: it moves `initial_conditions.json` and `post_study_stages.json`
  (either legacy generation, including the deprecated `stages` key) into
  `boundary_conditions.json` and the `post_study_thermal_stages` / `post_study_water_stages`
  lists in `stages.json`, in one step. All decks are planned before any file is written, so
  one refused deck writes nothing (exit 1; usage errors exit 2), and a second run reports
  `already current`. `test_boundary_conditions.py` covers it. `post_study_stages.py
  DECK_DIR [DECK_DIR ...]` rewrites each deck's `post_study_stages.json` from the deprecated
  `stages` format: `stages` becomes `thermal_stages` (kept with `thermal_bounds` only when a
  thermal is anticipated, dropped otherwise), and `water_bucket_stages` is the calendar the
  deprecated format resolves to on a deck with a travel-time arc, so migrating does not change
  results. `boundary_conditions.py` imports it for that padded water calendar.
  `test_post_study_stages.py` covers it; its `validate` cases need `NOVOMODELO_BIN` to point
  at a built `novomodelo` binary and skip without it.
- **`pre-commit`** — the git pre-commit hook. Install with
  `ln -sf ../../scripts/pre-commit .git/hooks/pre-commit`.
- **`build-profiling.sh`** — builds with the `profiling` profile into
  `target/perf/`, linked with GNU `ld` so `perf` can unwind call stacks; x86_64
  Linux only, runs from anywhere. Usage and the profiling workflow are in
  `docs/profiling.md`.
- **`loc-stats.sh`** — refreshable reporting tool (not a CI gate): Rust line
  counts split into production vs test, per crate and global, plus test-function
  counts. `--nextest` adds the runtime test count, `--worktree`/`--csv` vary the
  source and output format.
- **`measure_cut_selection.py`** — reporting tool (not a CI gate): runs `level1`
  with all states and with state windows, and a simulation of all cuts against
  active cuts, on a case, and reports lower bound, simulated cost, wall time and
  peak memory.
- **`measure_run_wallclock.py`** — reporting tool (not a CI gate): compares
  training and simulation wall-clock of two `novomodelo` binaries on given
  cases.

## `ci/` — quality gates

Most gates fail the build on violation; the ones marked _advisory_ never fail.
The shared `cfg(test)`-boundary helpers live in `ci/lib/comment_scan.sh` (it is
sourced, not executed; running it directly self-checks that the holdout gates
still carry the canonical boundary regex).

| Script                               | Purpose                                                                                                    |
| ------------------------------------ | ---------------------------------------------------------------------------------------------------------- |
| `check-doc-paths.sh`                 | Repo-relative paths in README/CONTRIBUTING/CLAUDE.md resolve against the tree.                             |
| `check_doc_voice.py`                 | No promotional voice or unpinned "typical" numbers in prose (doc-integrity §5/§2).                         |
| `check-doc-placeholders.sh`          | No placeholder text (TODO/TBD/…) in shipped docs.                                                          |
| `check-docs-examples.sh`             | A fresh `init`→`run` matches the expected output structure (needs the release binary; `--build`).          |
| `check-cut-selection-measurement.sh` | `measure_cut_selection.py` on `1dtoy` reports every variant, finite values (release binary; `--build`).    |
| `check-no-plan-leaks.sh`             | No plan-structure tokens (`Epic`/`ticket`/…) in shipped artifacts.                                         |
| `check-comment-refs.sh`              | No un-rottable `file.rs:NNN`-style references in shipped comments.                                         |
| `check-comment-line-refs.sh`         | No drift-prone line references in shipped comments and stubs.                                              |
| `check-comment-banners.sh`           | Flags in-function banner-divider comments (advisory).                                                      |
| `check-comment-bloat.sh`             | Ranks comment-bloat candidates (advisory; also surfaced by `quality-report.sh`).                           |
| `check-allow-rationale.sh`           | Every `#[allow]` carries a `// Rationale:` (E4; diff-scoped via `BASE_REF`).                               |
| `check-fixture-tables.sh`            | No hand-built bounds/penalties table in `novomodelo-sddp` test code outside its allowlist (`--verify`).    |
| `check-infra-genericity.sh`          | No algorithm-specific vocabulary in the infrastructure crates' production code outside its allowlist (`--verify`). |
| `check-mpi-slurm-paths.sh`           | The MPI SLURM workflow's paths filter holds every crate `novomodelo-cli` is built from and the root build inputs (`--verify`). |
| `check-cut-selection-determinism.sh` | No fast-math, runtime CPU detection or target feature/cpu flag in own or build-read code; see `deny.toml`. |
| `check-deny.sh`                      | cargo-deny on the workspace and on `crates/novomodelo-python` (all checks on both), at the version it pins (`--print-version`). |
| `check-release-kernel.sh`            | A built x86_64 Linux binary, archive or wheel has no packed FMA instruction (run on the release builds).   |
| `check_binding_version.py`           | `crates/novomodelo-python` (manifest and lockfile) has the workspace version; the binding is outside the workspace, so it cannot inherit it. |
| `check_python_parity.py`             | Both write paths call the same set of `novomodelo_io` / `novomodelo_sddp::policy::orchestration` writers, and each phase writer calls `write_success_marker` as its last write. |
| `check_schemas.sh`                   | Exported JSON schemas match the source types (needs the release binary; `--build`).                        |
| `run-mpi-launcher-gates.sh`          | Runs the MPI world-size gates at 2 and 4 ranks, each rank passing; an oversized world must be refused.     |
| `quality-report.sh`                  | Advisory code-quality hotspot report; also runs the comment-bloat advisory.                                |
| `lib/comment_scan.sh`                | Shared `cfg(test)`-boundary helpers, sourced by the comment gates.                                         |
| `allow-rationale-allowlist.txt`      | Allowlist consumed by `check-allow-rationale.sh`.                                                          |
| `fixture-tables-allowlist.txt`       | Allowlist consumed by `check-fixture-tables.sh`.                                                           |
| `infra-genericity-allowlist.txt`     | Allowlist consumed by `check-infra-genericity.sh`.                                                         |

## `gen/` — generators

| Script                     | Purpose                                                                                                    |
| -------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `inject_dist_licenses.py`  | Bundle license files into the built Python wheels and sdist (used by `release-python.yml`).                 |
| `sync-kiro-steering.py`    | Project the `.claude/` rule set onto `.kiro/steering/*.md` (translates front-matter). Run after editing rules. |
