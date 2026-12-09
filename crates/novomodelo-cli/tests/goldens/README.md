# CLI output goldens

Whole-stream expected output of the `novomodelo` binary, compared byte for byte by
`tests/common/golden.rs`. A golden pins stream placement, line order, trailing
whitespace and ANSI bytes, which substring assertions cannot.

## Layout

```text
goldens/{en,pt-br,neutral}/{unit,e2e}/<name>.{txt,stdout,stderr,manifest}
```

- `unit/` holds output of a line builder called directly, as `<name>.txt`.
- `e2e/` holds output of a spawned binary, one `<name>.stdout` and one `<name>.stderr`
  per run, plus a `<name>.manifest` for a file tree the run writes.
- `assert_golden("e2e/<name>.stdout", &text)` reads `goldens/en/...` in the default build
  and `goldens/pt-br/...` with `--features pt-br`; `assert_neutral(...)` reads
  `goldens/neutral/...` in both.

## Oracles

- `en`: the frozen differential oracle of base `1da78c4e`. Its bytes are the output the
  default binary must keep producing.
- `pt-br`: characterization of the Portuguese build, reviewed line by line against the
  translation glossary. Independence comes from that review, not from a second
  implementation.
- `neutral`: output both builds must share, such as `validate --json` stdout and the
  `init` manifest. Neither locale touches it.

## Blessing

A missing golden or a mismatch fails the test. The helper never writes under `goldens/`;
it writes the actual output to `target/golden-actual/<en|pt-br|neutral>/<name>` and
prints the command that blesses it.

1. Run the test and read the panic message (first differing line, both sides).
2. Review `target/golden-actual/...` against the intended output.
3. Copy it into place with the printed `cp` command.

Once the English capture is complete, English and neutral goldens are never re-blessed:
a byte change in them is a regression of the default binary.

## Masks

A golden holds only stable bytes. A value that changes between runs is masked by a rule
list passed to `normalize` before the comparison. No rule is a blanket digit pattern.

| Rule | Example input | Masked |
| --- | --- | --- |
| `Substitute { expected, placeholder }` | `/tmp/.tmpAb12/case` | `<TMP>/case` |
| `Erase { anchor, class: Sci }` | `Lower bound:  2.06161e7` | `Lower bound:  #.#####e#` |
| `Erase { anchor, class: Fixed }` | `Gap: -12.345%` | `Gap: #.###%` |
| `Erase { anchor, class: Int }` | `LP solves: 5632/400` | `LP solves: #/400` |
| `Erase { anchor, class: Hms }` | `Elapsed: 00:01:02` | `Elapsed: ##:##:##` |
| `Erase { anchor, class: Duration }` | `in 1.2s (5 iterations` | `in <DURATION> (5 iterations` |
| `Erase { anchor, class: Eol }` | `  Host:      node-1` | `  Host:      <ERASED>` |

- `Substitute` replaces every occurrence of a known value and fails when the value is
  absent, so a version or path that silently changed is caught.
- `Erase` acts after every occurrence of its anchor and rewrites only the token that
  follows, keeping its shape. It fails when the anchor occurs nowhere, or when the token
  after it does not parse as its class.
- `Fixed` erases an optional leading sign together with the number, because a value such
  as a gap changes sign between solver backends; `Sci` keeps its sign.
- `Duration` matches exactly `<digits>ms`, `<digits>.<digits>s`, `<digits>m <digits>s` or
  `<digits>h <digits>m`, so a following space, `(` or ANSI escape survives.
- A text-bearing anchor is the full printed label, indent and padding included
  (`  Lower bound:  `), taken from the catalog constant that holds that exact value, so
  translated output keeps matching its anchors.
