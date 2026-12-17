---
inclusion: fileMatch
fileMatchPattern: 'crates/novomodelo-cli/src/i18n/**'
---

<!-- GENERATED FILE — DO NOT EDIT.
     Source of truth: .claude/rules/cli-i18n.md
     Regenerate: python scripts/gen/sync-kiro-steering.py -->

# CLI i18n catalog

The catalog under `crates/novomodelo-cli/src/i18n/` holds every localized terminal string. These invariants hold for every item in it.

- **Terminology.** The single source is `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md` (repository `novomodelo-docs`), section `Mensagens do terminal`. Do not coin a translation that the glossary does not list.
- **Dispatch.** Both locales always compile; only `Active` is cfg'd, as a re-export. No trait method has a default body. Dispatch is static.
- **Self-contained.** No `crate::` path and no `#[cfg(test)]` under `src/i18n/**`. Signatures use std or dependency types only, so that `tests/common` can include the catalog with `#[path]`.
- **Item shapes.** Fixed text is an associated `&'static str` const. Parametrized text is a method returning `String`. Counts are passed raw so each locale inflects them. Verbatim values (paths, identifiers, free-form library strings, embedded solver, serde and OS text, styled fragments) are `impl Display` arguments. The catalog never calls `console::style`.
- **Tracing bodies.** A CLI-authored tracing message body at `warn` or `error` level is an `ErrorText` item; `CommandText` holds only non-diagnostic status lines.
- **Library findings and warnings.** `DiagnosticText` holds library-originated validation findings and coded tracing warnings. A finding's `(entity)` part renders from the typed locator recorded on the entry when it has one (every prose entity does), through the catalog's entity-type table, else from the recorded `entity` string verbatim (a literal machine token or a row address); `validate --json` keeps the English string. A new finding that names an entity in prose records it through `ValidationContext::record_at`, never as a pre-rendered string, because a novomodelo-io test fails otherwise. Library warning codes are keyed by the exported `WARNING_CODES` lists, and every exported code has a `PtBr` arm.
- **Library errors.** A library error frame is an `ErrorText` item taking the whole enum: `En` is the library `Display`, `PtBr` an exhaustive `match`. Each typed payload the library carries inside an error or warning (reason, detail, warning, boundary line) renders through a `PayloadText` item in `payload_en.rs` / `payload_pt_br.rs`, also an exhaustive `match` with no `_` arm. Text is embedded verbatim only when the catalog cannot or need not translate it: internal invariant text (`Internal(String)` arms), which only a defect triggers; external text (serde, Arrow and Parquet, solver, postcard, MPI, OS), which the library does not author; the free-form `message` of an `OutputError` (`SerializationError`, `SchemaError`, `ManifestError`) on writing and on reading, policy-checkpoint refusals included; the `fpha_fitting_error` arms that input validation rules out before fitting; and the free-form detail fields the library has not typed. The CLI README section "Text that stays in English" is the full inventory; change it in the same commit as any verbatim embed.
- **Help and parse errors.** Clap-rendered help text (abouts, argument and value help, headings, usage title, help flag, help subcommand) is a `HelpText` const. Command-line parse-error text is an `ErrorText` item rendered by `crates/novomodelo-cli/src/parse_error.rs`; an unrecognised parse-error shape falls back to clap's English whole.
- **Numbers.** Format numbers only through `NumberText`. Both locales use `.` as the decimal separator and the same scientific format.
- **Never translated.** Only literal machine tokens stay English: commands and flags, paths and file names, input-file keys and enum values, JSON keys and the collection and key names in locators (`hydros[hydro_id=3]`), expression function names (`bus_load_value`), rule IDs and bracketed kinds, counter labels, solver names, MPI thread-level names, ISO dates, units (`ms`, `s`, `%`), the issue URL, `termination_reason` and provenance tokens, and embedded solver or serde text. A model type name followed by an id (`Hydro 3`, `GenericConstraint 1`) is prose and takes its glossary term (`UHE 3`, `restrição genérica 1`). The one residue is row addresses (`HydroBoundsRow[3]`).
- **Typography.** Accents are precomposed (NFC). indicatif template placeholders stay verbatim. Label widths are per locale: the progress-bar labels (`TRAINING_TEMPLATE`, `SIMULATION_TEMPLATE`, `*_LOG_LABEL`) pad to 11 columns in English and 12 in pt-BR.
- **Output boundary.** No catalog output reaches `validate --json` stdout or any file writer.
- **Mask anchors.** A label that a golden test uses as a mask anchor is a `const` (padded when the label is column-aligned), and every locale's method that prints the label builds its output from that const, never from a re-typed copy. Otherwise the anchor occurs zero times in that locale's output and the golden harness panics.
- **Call-site import.** `use crate::i18n::{Active as T, <Area>Text};` is the sanctioned form, an exception to `imports.md` §2(i).
- **Review.** `python3 scripts/i18n/compare_goldens.py` shows the en and pt-BR goldens side by side; `--changed <ref>` limits it to a change, `--untranslated` lists English residue to check against the CLI README's "Text that stays in English".
- **Delegation.** Outside `impl NumberText for PtBr`, a delegation to `En` marks an untranslated item, and the pt-br binary prints English for it until it is translated. `impl NumberText for PtBr` delegates permanently because both locales share the numeric format.
