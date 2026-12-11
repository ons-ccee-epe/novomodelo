# novomodelo-cli

Command-line interface for the [Novomodelo](https://github.com/ons-ccee-epe/novomodelo) power systems ecosystem.

Provides five subcommands for running SDDP studies, scaffolding case
directories, validating input data, and inspecting build
information from the terminal.

## When to Use

Use `novomodelo-cli` when you want to run a complete SDDP study — training and
simulation — from the command line without writing Rust or Python code. For
programmatic embedding of the solver, depend on `novomodelo-sddp` directly.

## Key Subcommands

- **`init`** — scaffold a new case directory from an embedded template
- **`run`** — load a case directory, train an SDDP policy, and run simulation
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

Under MPI, a failure while loading or training ends the job through
`MPI_Abort`: rank 0 requests the failure's code and the other ranks `4`, and the
launcher reports whichever request reaches it first. A multi-rank run can
therefore exit `4` for any failure of those phases.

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

```bash
cargo build -p novomodelo-cli --release --features pt-br
```

The resulting binary prints progress, summaries, run messages, `init`, `validate`,
`schema` and `version` text, validation findings, library error messages,
library warnings, `--help` text and command-line parse errors in Brazilian
Portuguese.

Nothing else changes. Files written to disk, `validate --json` stdout, and the
case files `init` generates are identical to the English build. There is no
runtime language switch: the language is fixed when the binary is compiled.
Published release binaries are English.

### Text that stays in English

- Free-form details inside translated error and finding messages, printed as
  received: parse and schema error messages, configuration and simulation
  setup messages, stochastic-model error details, the descriptions of
  non-validation constraint errors, the defect text of an invalid bus-deficit
  curve, the message for a stage that cannot be resolved, and the entity family
  that some block-bounds findings name (for example `Hydro unit group N`).
- Season-cycle names (`Monthly`, `Weekly`, `Custom`), printed as identifiers.
- Parts of some library warnings: the method list in the warning for an
  out-of-sample noise method that is not implemented (joined with `or`), the
  named fields printed after the Portuguese sentence, and the `grupo(s)` form
  of the partially-resolved-groups warning.
- The `validate` warnings about a loaded policy and about inflow residuals, and
  the boundary reconciliation lines `validate` prints after the translated
  boundary date (tally, dropped source slots, PAR-order differences).
- The boundary summary's detail lines from the library: the dropped source
  slots after the translated label, and the PAR-order differences.
- Library `info` and `debug` events.
- Tracing level labels and field names.
- Solver, serde, postcard and operating-system messages.
- Rust panic messages.
- The parser's detail after a command-line value error, printed as received (for
  example the accepted range of a numeric value).
- A command-line parse error whose shape the build does not translate, printed
  whole in English (for example an option that exists only on a subcommand).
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
