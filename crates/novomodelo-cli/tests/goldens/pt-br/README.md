# pt-BR CLI output goldens

Characterization goldens of the pt-BR binary (`--features pt-br`), read by
`tests/common/golden.rs` in place of `goldens/en/` when that feature is on. Layout, masks and
the blessing flow are those of `../README.md`.

- Each file is reviewed against `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`.
- They are the exact text the docs pages quote.
- Re-bless a changed file by `cp` from `target/golden-actual/pt-br/<name>`, after reading it
  against the glossary. Never edit a golden by hand.
- Legitimate English residue (library text, identifiers) is expected and listed in the CLI
  README.
- Neutral output lives in `../neutral/` and is shared by both locales; it is not copied here.
