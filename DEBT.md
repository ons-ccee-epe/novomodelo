# DEBT register

Ids are zero-padded: `DEBT-001`, `DEBT-002`, and so on. Allocate the next id
by scanning this register for the highest id present and taking `max+1`. An id
is unique within this register and is never reused, because a `DEBT(` breadcrumb
in source cites it permanently.

An entry's state is the section it sits in. Paying an entry moves it verbatim
from `## Open` to `## Paid` with its `paid:` line appended. An entry is never
deleted and never renumbered.

## Entry Format

```
### DEBT-<nnn>
what:      one-line description of the shortcut/smell and where (file:symbol)
why-now:   the deliberate-prudent reason it was taken (or "inadvertent — found")
quadrant:  deliberate|inadvertent x prudent|reckless
interest:  what it slows / risks, and whether it compounds
payoff:    the concrete remediation
trigger:   the event that forces payoff
owner:     who closes this entry
blast:     files & consumers affected; tests that must pass
origin:    the plan and ticket that minted this entry
paid:      the ticket that paid it off (written only on retirement)
```

## Open

### DEBT-001
what:      crates/novomodelo-sddp/src/lp/builder/layout/tests.rs:useful_volume_fold_unresolvable_hydro_id_fires_debug_assert is a #[should_panic] test of a debug_assert! with no debug-only gate, so it fails under `cargo test --release`
why-now:   inadvertent — found while gating the sibling debug_assert! tests in lp/builder/entries.rs
quadrant:  inadvertent x prudent
interest:  a release-profile test run reports a false failure, which hides real release-only regressions; it compounds with every new ungated should_panic test of a debug_assert!
payoff:    gate the test on debug assertions (#[cfg(debug_assertions)], or #[cfg_attr(not(debug_assertions), ignore = "...")]), as the entries.rs tests are gated
trigger:   adding a release-profile test job to CI, or the next edit to lp/builder/layout/tests.rs
owner:     novomodelo-sddp maintainers
blast:     crates/novomodelo-sddp/src/lp/builder/layout/tests.rs only; `cargo test -p novomodelo-sddp --lib` must pass in debug and in release
origin:    found on branch feat/generic-constraint-stage-volume while adding the stage-volume builder guard; not introduced by that work

### DEBT-002
what:      novomodelo-sddp integration tests hold test-local generic_constraint_bounds.parquet writers beside the shared tests/common/parquet_fixtures.rs:write_generic_constraint_bounds — tests/deterministic.rs (the inline writers and the module-local write_generic_constraint_bounds), tests/cut_basis.rs:write_generic_constraint_bounds_parquet, tests/anticipated_scenarios.rs:write_constraint_bounds_parquet — and tests/template_integration/generic_constraints.rs restates the GenericBoundsRow tuple alias
why-now:   deliberate — the stage-volume work adds the shared writer for its own decks and leaves the pre-existing copies, to keep the change to the stated capability
quadrant:  deliberate x prudent
interest:  a change to the bounds parquet schema (a new column, a type change) must be repeated in every copy; a missed copy writes a file the loader refuses or reads differently, and each new test that copies a local writer adds one more
payoff:    replace each test-local writer with a call to common::parquet_fixtures::write_generic_constraint_bounds and delete the local copies, in a structure-only change
trigger:   the next change to the generic_constraint_bounds.parquet schema, or the next edit to one of the listed writers
owner:     novomodelo-sddp maintainers
blast:     crates/novomodelo-sddp/tests/{deterministic.rs,cut_basis.rs,anticipated_scenarios.rs,template_integration/generic_constraints.rs}; the deterministic, cut_basis, anticipated_scenarios and template_integration test binaries must pass with --features test-support, slow-tests included
origin:    recorded on branch feat/generic-constraint-stage-volume when the shared bounds writer was planned; the local copies predate that work

### DEBT-003
what:      crates/novomodelo-sddp/src/lp/builder/entries.rs:fill_generic_constraint_entries guards a stage-volume term (hydro_outflow_volume, hydro_diversion_volume, pumping_volume) on a per-block generic row with a debug_assert! only, so a System built through SystemBuilder in a release build gets per-block rows, each carrying the whole-stage volume, with no error
why-now:   deliberate — novomodelo-io refuses every input that would split a volume row (build_variable_ref, check_stage_volume_constraints), so no case loaded by the CLI or the Python bindings reaches the builder with one; the work kept the builder change to the stated capability
quadrant:  deliberate x prudent
interest:  a library caller that builds a System by hand and splits a volume row per block gets a model that counts the stage volume once per block, silently; it compounds only as SystemBuilder callers outside novomodelo-io appear
payoff:    refuse the composition in SystemBuilder::build in every build profile (or force a row with a volume term to stage level in the layout), with a test that pins the refusal
trigger:   a SystemBuilder caller outside novomodelo-io that builds generic constraints, or the next change to the stage-level collapse rule (constraint_collapses_to_stage_level)
owner:     novomodelo-sddp maintainers
blast:     crates/novomodelo-core (SystemBuilder::build), crates/novomodelo-sddp/src/lp/builder/{entries.rs,layout.rs}; the novomodelo-io stage-volume validation tests and the template_integration generic-constraint tests must pass
origin:    recorded on branch feat/generic-constraint-stage-volume from the review of its stage-volume builder guard

### DEBT-004
what:      crates/novomodelo-sddp/src/policy/policy_export.rs:lag_period_reference_dates stamps ENTITY_SLOT_DATE_SENTINEL on every inflow-lag slot of every pool whenever the system's stage sequence crosses a season-resolution step (crosses_resolution_step), so a multi-resolution boundary load copies lags by identity without the reference-date check
why-now:   deliberate — the calendar walk names different periods from the ones the lag kernel holds past a month-to-quarter step (d30 terminal pool, sparse ring map), so a dated stamp there would reject or copy wrongly; a replay-based walker is a new walker
quadrant:  deliberate x prudent
interest:  a multi-resolution study loading a boundary policy cannot detect a different past; pools whose lag walk stays inside one resolution (d30 monthly pools) are undated too; it compounds with every multi-resolution study put into production
payoff:    per-slot windows carried through the kernel's own lag transitions, after the suspected rebuild-stage lag-kernel shift is investigated; assess the scoped variant (sentinel only on slots whose backward walk reaches the step) first
trigger:   a multi-resolution study loading a boundary policy in production, or a fix to the kernel's rebuild stage
owner:     sddp-specialist with hpc-rust-developer
blast:     crates/novomodelo-sddp/src/policy/policy_export.rs and the boundary-load reconcile path that reads the stamps; the d30 deterministic cases and inflow_lag_stamps_are_undated_across_a_season_resolution_step must pass
origin:    recorded on branch test/lag-fronteira-mes-civil by the boundary-lag-period-dating plan, carve-out of multi-resolution dating

### DEBT-005
what:      the pre-study seed walk (derive_inflow_seeds, StitchedSeasonMap in crates/novomodelo-stochastic) does not fold ISO week 53 into week 52, while PAR fitting (par/aggregate.rs) and the in-study lag kernel (par/lag_transition.rs:compute_period_transition) do; crates/novomodelo-sddp/src/policy/policy_export.rs:first_window_of_period carries the breadcrumb because its fold covers study stages only
why-now:   inadvertent — found by the stamp-to-kernel cross-link on the weekly_53 fixture
quadrant:  inadvertent x prudent
interest:  a weekly study whose first stage follows a 53-week ISO year seeds season 0's lag 1 with week 53 alone, although the model was fitted on the 14-day mean of weeks 52 and 53; the stamps stay correct because they follow slot content, so only the seeded lag value is off, and it does not compound
payoff:    fold week 53 into week 52 in the seed walk, with a test that the seed walk and the kernel agree on the period each lag slot holds
trigger:   a weekly study starting after a 53-week ISO year, or the next change to the seed walk
owner:     sddp-specialist with hpc-rust-developer
blast:     crates/novomodelo-stochastic seed walk (derive_inflow_seeds, StitchedSeasonMap), crates/novomodelo-sddp/src/policy/policy_export.rs:first_window_of_period, the weekly_53_week_iso_year and weekly_53_seed_regime pins, the weekly_53 row of inflow_lag_stamp_is_the_window_the_kernel_finalized_for_that_slot
origin:    recorded on branch test/lag-fronteira-mes-civil by the boundary-lag-period-dating plan, found by the stamp-to-kernel cross-link

### DEBT-006
what:      on the d28 calendar the lag kernel inserts a phantom period (crates/novomodelo-stochastic/src/par/lag_transition.rs:compute_period_transition, crates/novomodelo-stochastic/src/season_cast/mod.rs:find_season_year_monthly, crates/novomodelo-stochastic/src/par/lag_kernel.rs:advance_lag_chain): a stage whose declared season has no day in its span resolves to an empty window through the `candidate_year + 1` fallback and finalizes at weight 0, which closes stage 3's 1/31 May spillover as its own lag, so pool 5's chain is [May, sliver, April] against the fitted [May, April, March]
why-now:   inadvertent — found by the stamp-to-kernel cross-link on the d28 calendar; the stamps follow the calendar walk the PAR model was fitted on, not the sliver
quadrant:  inadvertent x prudent
interest:  a study with `inflow_lags` true on an overlapping weekly and monthly calendar holds a one-day period in a lag slot and shifts every older lag one period late, so the PAR lags the model was fitted on are misread; no shipped study reaches it (the d28 deck sets `inflow_lags` false on every stage), and it does not compound
payoff:    a kernel plan with formulation sign-off, choosing among (i) a setup validator that rejects a stage with zero overlap with its declared season, (ii) treating a weight-0 stage with no window of its own as non-finalizing, so the spillover carries into the next same-season accumulation, (iii) revisiting support of overlapping calendars by construction; then enable the slot-content check on the d28 row
trigger:   any study with `inflow_lags` true on an overlapping calendar, or a value test on d28
owner:     sddp-specialist with hpc-rust-developer
blast:     crates/novomodelo-stochastic (par/lag_transition.rs, season_cast, par/lag_kernel.rs), the d28 stamps pin in crates/novomodelo-sddp/src/policy/policy_export.rs, the d28 row of inflow_lag_stamp_is_the_window_the_kernel_finalized_for_that_slot; the d28 deterministic case and the lag-kernel unit tests must pass
origin:    recorded on branch test/lag-fronteira-mes-civil by the boundary-lag-period-dating plan, found by the stamp-to-kernel cross-link on d28; reproduction: the d28 row of the test with the slot-content check (exact shares and contributing periods) enabled
note:      the same `candidate_year + 1` fallback in `find_season_year_monthly` also resolves a label that disagrees with its stage dates to the next year, which blocks shifted-label decks: a stage declaring another month than its dates give is refused at load, and a stage shortened to pass that check puts the declared month, which has no day in the stage, a year late and out of reach of the lag-seed observations (the load refusal is pinned by `destination_with_season_id_disagreeing_with_start_date_is_refused_at_load` in crates/novomodelo-sddp/tests/cut_basis/boundary_period_dated_load.rs)

### DEBT-008
what:      training/dictionaries/entities.csv (crates/novomodelo-io/src/output/dictionary.rs:write_entities_csv) has no rows per load: there is no load entity_type_code, so a consumer cannot find the name or the bus of a load in the output dictionary
why-now:   deliberate — a new entity_type_code is a one-way door in the dictionary format (consumers already read the existing codes); the only consumer today, the novomodelo-bridge panel, maps load to bus from the case's system/loads.json
quadrant:  deliberate x prudent
interest:  each consumer that needs the name or the bus of a load from the outputs alone has to open the input case; it does not accumulate while only the bridge consumes
payoff:    choose and document an entity_type_code for a load (carrying the load's bus_id), write the rows in write_entities_csv, update the dictionary schema and description and the CHANGELOG, and switch the bridge panel's map to the dictionary
trigger:   the first consumer that needs load rows in this CSV
owner:     novomodelo-io maintainers, with data-model-format-specialist
blast:     crates/novomodelo-io/src/output/dictionary.rs and the dictionary tests; consumers of entities.csv (the novomodelo-bridge panel)
origin:    recorded on branch feat/entidade-carga by the load-as-entity plan, when the bridge panel began mapping load to bus from system/loads.json

## Paid

### DEBT-007
what:      the novomodelo-python wheel at the boundary-lag-period-dating wheel point was never built nor import-smoked: `(cd crates/novomodelo-python && maturin build --release)` and the fresh-venv `python -c "import novomodelo, novomodelo.io; print(novomodelo.__version__)"` (ticket-013 AC1 and AC2) were skipped; only the Rust crate was checked (`cargo build` and clippy of crates/novomodelo-python exit 0)
why-now:   deliberate — maturin is not installed and the operator forbade installs for this run; the operator tests manually on 2026-12-02
quadrant:  deliberate x prudent
interest:  maturin-only failures (pyproject or feature config, packaging, import errors) stay invisible until the manual run; the sibling hpc-model-utils plan pins this SHA and its novomodelo-dependent tests are skipped too, so a failure first shows in the operator's manual run; it does not compound
payoff:    at the recorded SHA, in a fresh venv, run the two commands, record the .whl name on the README `Wheel point:` line and move this entry to Paid; a failure becomes a fix ticket, never an edit of the SHA
trigger:   the operator's manual test on 2026-12-02, or any consumer installing the wheel from this branch
owner:     operator, with python-native-extension-developer
blast:     crates/novomodelo-python packaging only; no source change expected
origin:    recorded on branch test/lag-fronteira-mes-civil by the boundary-lag-period-dating plan, ticket-013 (decision 9); if the epic-02 commit is amended or rebased, re-pin the SHA
paid:      operator manual test of 2026-12-04 at 5135d890: `maturin build --release` produced novomodelo_python-0.22.0+lag-cp312-abi3-manylinux_2_38_x86_64.whl (local version tag, never committed) and `import novomodelo, novomodelo.io` succeeded in a fresh venv; the novomodelo-bridge suite (5547 passed) and a real-deck run (decomp-10min) passed against that wheel
