# novomodelo-cli

Command-line interface for the [Novomodelo](https://github.com/ons-ccee-epe/novomodelo) power systems ecosystem.

Provides subcommands for running SDDP studies, scaffolding case
directories, validating input data, and inspecting build
information from the terminal.

## When to Use

Use `novomodelo-cli` when you want to run a complete SDDP study — training and
simulation — from the command line without writing Rust or Python code. For
programmatic embedding of the solver, depend on `novomodelo-sddp` directly.

## Key Subcommands

- **`init`** — scaffold a new case directory from an embedded template
- **`run`** — load a case directory, train an SDDP policy, and run simulation
- **`statistics`** — rebuild the statistics trees of an existing run directory without solving
- **`validate`** — validate a case directory and print a structured diagnostic report
- **`schema`** — manage JSON Schema files for case directory input types
- **`version`** — print version, solver backend, and build information

## Exit Code Contract

All subcommands map failures to a typed exit code through the `CliError` type
(`src/error.rs`). The mapping is stable across releases:

| Exit Code | Variant      | Cause                                                                                                                                                                            |
| --------- | ------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `0`       | Success      | Command completed without errors                                                                                                                                                 |
| `1`       | `Validation` | Case directory failed the validation pipeline                                                                                                                                    |
| `2`       | `Io`         | Filesystem error during loading or output                                                                                                                                        |
| `3`       | `Solver`     | LP infeasible or numerical solver failure during training/simulation                                                                                                             |
| `4`       | `Internal`   | Communication failure or unexpected state                                                                                                                                        |
| `5`       | —            | `novomodelo run` only: a SIGTERM or SIGINT stopped training at an iteration boundary; the training outputs and policy checkpoint were written and a configured simulation was skipped |
| `101`     | —            | A panic: a defect, not a reported failure                                                                                                                                             |

Under MPI, a failure that every rank agrees on, such as a failed case or policy
load, a failed study setup on any rank, a failed training or a failed output
write, ends every rank with the failing rank's code. A failure that one rank
meets while the others wait in a collective, such as a failed broadcast between
ranks, ends the job through `MPI_Abort`, and the launcher reports the code of
the first rank that aborts.

Exit code `5` is not a failure and has no `CliError` variant. Under MPI every
rank exits 5, so the launcher reports 5. When writing the training outputs or
the skipped-simulation files fails, the run exits with that failure's code
instead. A signal received before training starts, or during a simulation,
terminates the process by that signal, and so does a second SIGINT in a
single-process run. Shells report 128 plus the signal number: 130 for SIGINT,
143 for SIGTERM. Under MPI a repeated SIGINT only repeats the stop request, and
aborting is left to the launcher.

A panic is a defect, not a reported failure, and exits 101. Under MPI the
panicking rank of `novomodelo run` aborts the whole job, so the launcher reports
101 and no rank is left waiting in a collective.

This contract enables `novomodelo run` to be driven from shell scripts and batch
schedulers by inspecting the process exit code. `CliError` also carries the
`From` conversions that route every upstream error type (`novomodelo_io::LoadError`,
`novomodelo_io::OutputError`, `novomodelo_comm::BackendError`, `novomodelo_sddp::SddpError`,
`novomodelo_sddp::SimulationError`) onto one of its variants.

## Output and Terminal Behavior

- **`novomodelo run`** writes a live progress bar to stderr and a run summary after
  completion (both suppressed in `--quiet` mode). Error messages are always
  written to stderr.
- **`novomodelo validate --json`** prints a single JSON object to stdout — stdout is
  reserved for machine-readable output.

## Portuguese (pt-BR) build

The archives and installers attached to each GitHub release, `novomodelo-mpi`
included, are this build. To build it from source:

```bash
cargo build -p novomodelo-cli --release --features pt-br
```

The resulting binary prints progress, summaries, run messages, `init`, `validate`,
`schema` and `version` text, validation findings, library error messages,
library warnings, `--help` text and command-line parse errors in Brazilian
Portuguese.

Nothing else changes. Files written to disk, `validate --json` stdout, and the
case files `init` generates are identical to the English build. There is no
runtime language switch: the language is fixed when the binary is compiled, and
a build without `--features pt-br`, `cargo install --locked novomodelo-cli`
included, prints English.

### Text that stays in English

- Internal invariant text that only a software defect can trigger, printed as
  received inside the translated error message.
- The text of a hydro production-function (FPHA) fitting error that input
  validation rules out before fitting, printed inside the translated message.
- Text from the JSON reader (serde) inside a parse or schema error, printed
  after the Portuguese position (for example `dado inválido na linha 30, coluna
  23: unknown variant ...`).
- Text from the Arrow and Parquet reader inside a parse error.
- Free-form details that some errors carry, printed as received inside a
  translated frame: the reason of an invalid reservoir-filling setting, the
  detail of a violated file constraint, the reason of a missing scenario
  source, the message of an invalid forebay table, the operation named by
  an oversized MPI payload, and the message of an unexpected schema in a
  statistics input file.
- Row addresses such as `HydroBoundsRow[3]` in the parentheses before a finding.
- The state-family names of the boundary reconciliation report, printed as the
  report's tokens: `storage`, `inflow-lag`, `transit-bucket`, `anticipated` and
  `other-identity`.
- The details of an error while writing output files or reading a policy
  checkpoint (the message and the operating-system cause), printed after a
  Portuguese sentence that names the file or entity; for example
  `unsupported checkpoint manifest format_version ...`.
- Warnings from the stochastic-model export step, printed after the
  translated label.
- The `HistoricalResiduals` token in the warning about a scenario tree with
  fewer historical windows than the branching factor.
- The stock English text of the partially-resolved-groups warning, printed
  only when the build cannot decode the groups it carries.
- Library `info` and `debug` events.
- Tracing field names, and the `INFO`, `DEBUG` and `TRACE` level labels.
- Solver, serde, postcard, MPI and operating-system messages.
- Rust panic messages.
- A command-line parse error whose shape the build does not translate, printed
  whole in English.
- Identifiers: command and flag names, usage syntax (`[OPTIONS]`, `<COMMAND>`,
  `<CASE_DIR>`), possible-value names, file and directory paths, JSON keys and
  values, rule IDs, and `termination_reason` values.

## `novomodelo init`

Scaffolds a new case directory from a built-in template. This is the recommended
way to start a new study: the template provides a complete, valid case that passes
`novomodelo validate` out of the box and can be run immediately with `novomodelo run`.

### Arguments

| Argument      | Required              | Description                                   |
| ------------- | --------------------- | --------------------------------------------- |
| `<DIRECTORY>` | Yes (unless `--list`) | Path where the case directory will be created |

### Options

| Option              | Description                                                                  |
| ------------------- | ---------------------------------------------------------------------------- |
| `--template <NAME>` | Template name to scaffold. Required unless `--list` is given.                |
| `--list`            | List all available templates and exit. Mutually exclusive with `--template`. |
| `--force`           | Overwrite existing files in the target directory if it is non-empty.         |

### Available Templates

| Template | Description                                                         |
| -------- | ------------------------------------------------------------------- |
| `1dtoy`  | Single-bus hydrothermal system: 4 stages, 1 hydro plant, 2 thermals |

Templates are embedded at compile time (`src/templates.rs`, via
`include_bytes!`) from `examples/1dtoy/` at the workspace root, copied into
`OUT_DIR` by `build.rs` so the registry works under `cargo publish`.

### Usage Examples

```bash
# List all available templates
novomodelo init --list

# Scaffold the 1dtoy template into a new directory
novomodelo init --template 1dtoy my_study

# Overwrite an existing directory
novomodelo init --template 1dtoy my_study --force
```

After scaffolding, validate and run the case:

```bash
novomodelo validate my_study
novomodelo run my_study --output my_study/results
```

### Error Behavior

- Unknown template name: exits with code 1 (`CliError::Validation`) and lists
  available templates.
- Target directory is non-empty and `--force` is not set: exits with code 2
  (`CliError::Io`), with a hint to use `--force`.
- Write failure: exits with code 2 with the failing path in the error message.

## Links

| Resource      | URL                                                                 |
| ------------- | ------------------------------------------------------------------- |
| CLI reference | <https://docs.modelossetoreletrico.org.br/reference/cli-reference/> |
| Repository    | <https://github.com/ons-ccee-epe/novomodelo>                        |
| Changelog     | <https://github.com/ons-ccee-epe/novomodelo/blob/main/CHANGELOG.md> |

## Status

**Alpha** — API is functional but not yet stable. See the [main repository](https://github.com/ons-ccee-epe/novomodelo) for the current release.

## License

Apache-2.0
