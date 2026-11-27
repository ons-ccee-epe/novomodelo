#!/usr/bin/env bash
#
# check-rule-anchors.sh — the code citations of a rules file resolve, and its
# paths frontmatter is the one its Read clauses generate.
#
# The contracts of .claude/rules/sddp.md name the code that holds them in
# Read clauses (paths) and Pinned-by passages (paths and test names). A
# citation that no longer resolves makes a contract look pinned by code that
# does not exist. The gate fails on every cited path that does not resolve,
# every bare file name, every Pinned-by name that is neither defined nor
# allowlisted, every allowlist row that exempts nothing, and a paths
# frontmatter that is not the generated one.
#
# Usage: check-rule-anchors.sh [--verify | --write-paths] [--rules FILE] [--root DIR]
#   --root         the tree to resolve against; default: the repository root.
#   --rules        the rules file; default: <root>/.claude/rules/sddp.md.
#   --write-paths  write the generated paths block into the rules file instead
#                  of checking it.
#
# Blank lines separate paragraphs. A paragraph is read as one text whose line
# breaks are spaces, so a phrase or a backticked span may wrap.
#   Read clause:       from a line that begins with "Read:" to the end of its
#                      paragraph.
#   Pinned-by passage: from the first "Pinned by" or "pinned by" (whole words,
#                      any whitespace between them) of a paragraph to its end.
#
# A backticked span in a Read clause or a Pinned-by passage is a path when it
# is made of [A-Za-z0-9_./-] only and either ends in .rs .py .md .toml .sh
# .json .parquet or .fbs, or contains "/" and begins with crates/ docs/
# scripts/ examples/ schemas/ DEBT.md or tests/. A formula such as 1/|cells|
# or a label such as in-code/fpha-lateral-lag is not a path. A path resolves
#   relative to <root>                     when it begins with crates/ docs/
#                                          scripts/ examples/ schemas/ DEBT.md;
#   relative to crates/novomodelo-sddp/      when it begins with tests/;
#   relative to crates/novomodelo-sddp/src/  when it holds any other "/".
# A file name with no "/" is a bare path and never resolves.
#
# A backticked span in a Pinned-by passage is a name when it matches
# ^[a-z][a-z0-9_]*$ with at least one "_", or is a::b whose last segment does.
# A name resolves as "fn NAME" or "mod NAME" in a .rs file under crates/, or
# "def NAME" in a .py file under crates/ or scripts/.
#
# The frontmatter runs from a first line "---" to the next "---" line; its
# paths block is a "paths:" line and the indented lines that follow it. The
# generated block lists "crates/novomodelo-sddp/**/*.rs", then every path a
# Read-clause span resolves to outside crates/novomodelo-sddp/, once each, in
# byte order, each in double quotes. A path of a Pinned-by passage outside any
# Read clause is not in it. The check reports a block that differs from the
# generated one as "<rules>:1: stale paths frontmatter (run --write-paths)".
# --write-paths replaces the block, and nothing else, through a temporary file
# beside the rules file and mv; it writes nothing and exits 1 when a
# Read-clause path does not resolve or is bare.
#
# Allowlist: scripts/ci/rule-anchors-allowlist.txt under <root>, one
#   name  # class
# row per Pinned-by name that is not a fn, mod or def (a field, a label). A row
# is stale when its name resolves or no Pinned-by passage cites it. A renamed
# or removed test never gets a row: point the citation at its successor.
#
# --verify writes a fixture tree and rules file under $TMPDIR holding every
# resolution kind, a Pinned-by marker split across lines, the defect kinds (a
# stale paths frontmatter, a bare path, an unresolved path in a mid-paragraph
# Read line, an unresolved name in a lowercase pinned-by passage, a stale row
# of each kind) and spans that must not be reported (a formula, a label and a
# glob, a name before the passage, a path outside any clause, a name after
# "unpinned by"), and fails unless exactly the expected defects are reported,
# --write-paths refuses that rules file and leaves it unchanged, and two
# --write-paths runs on a second rules file each give its expected text. The
# fixture is always removed.
#
# Exit codes:
#   0 — Pass (or --verify succeeded, or --write-paths wrote the block).
#   1 — Fail: at least one defect (or --verify misreported, or --write-paths
#       found a Read path that does not resolve).
#   2 — Script error (bad invocation, rules file or root missing, no
#       frontmatter or no paths block in it).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly REPO_ROOT

readonly RULES_REL=".claude/rules/sddp.md"
readonly ALLOWLIST_REL="scripts/ci/rule-anchors-allowlist.txt"
readonly CRATE_REL="crates/novomodelo-sddp"
readonly CRATE_GLOB="$CRATE_REL/**/*.rs"

CLEANUP=()
cleanup() {
    [[ ${#CLEANUP[@]} -eq 0 ]] || rm -rf -- "${CLEANUP[@]}"
}
trap cleanup EXIT

# Emits one "R<TAB>line<TAB>span" row per path of a Read clause, one
# "P<TAB>line<TAB>span" row per other path and one "N<TAB>line<TAB>name" row per
# name, in file order; line is the line of the span's opening backtick.
EXTRACT_AWK="$(cat <<'AWK'
function line_of(pos,    i, ln) {
    ln = lnum[1]
    for (i = 1; i <= n; i++) { if (off[i] <= pos) ln = lnum[i]; else break }
    return ln
}
function is_path(s) {
    if (s !~ "^[A-Za-z0-9_./-]+$") return 0
    if (s ~ "[.](rs|py|md|toml|sh|json|parquet|fbs)$") return 1
    return index(s, "/") > 0 && s ~ "^(crates/|docs/|scripts/|examples/|schemas/|tests/|DEBT[.]md)"
}
function is_name(s) {
    return s ~ "^[a-z][a-z0-9_]*$" && index(s, "_") > 0
}
function name_of(s,    k) {
    if (is_name(s)) return s
    if (index(s, "::") == 0) return ""
    while ((k = index(s, "::")) > 0) s = substr(s, k + 2)
    return is_name(s) ? s : ""
}
function flush(    t, i, readpos, pinpos, base, rest, s, e, pos, a, b, span, ln, name) {
    if (n == 0) return
    t = ""
    for (i = 1; i <= n; i++) { off[i] = length(t) + 1; t = t text[i] " " }
    readpos = 0
    for (i = 1; i <= n; i++) if (substr(text[i], 1, 5) == "Read:") { readpos = off[i]; break }
    pinpos = 0
    base = 0
    rest = t
    while (match(rest, /[Pp]inned[ \t]+by/)) {
        s = base + RSTART
        e = s + RLENGTH
        if ((s == 1 || substr(t, s - 1, 1) !~ /[A-Za-z0-9_]/) && substr(t, e, 1) !~ /[A-Za-z0-9_]/) { pinpos = s; break }
        base = s
        rest = substr(t, base + 1)
    }
    pos = 1
    while ((a = index(substr(t, pos), "`")) > 0) {
        a = pos + a - 1
        b = index(substr(t, a + 1), "`")
        if (b == 0) break
        b = a + b
        pos = b + 1
        if (!((readpos > 0 && a > readpos) || (pinpos > 0 && a > pinpos))) continue
        span = substr(t, a + 1, b - a - 1)
        gsub(/[ \t]+/, " ", span)
        ln = line_of(a)
        if (is_path(span)) print (readpos > 0 && a > readpos ? "R" : "P") "\t" ln "\t" span
        if (pinpos > 0 && a > pinpos) { name = name_of(span); if (name != "") print "N\t" ln "\t" name }
    }
    n = 0
}
/^[ \t]*$/ { flush(); next }
{ n++; text[n] = $0; lnum[n] = NR }
END { flush() }
AWK
)"
readonly EXTRACT_AWK

# Run with mode=get, prints the paths block of the frontmatter; with mode=put,
# prints the file with that block replaced by ENVIRON["PATHS_BLOCK"]. Exits 3
# without a frontmatter, 4 when it is not closed, 5 without a paths block.
FRONTMATTER_AWK="$(cat <<'AWK'
NR == 1 && $0 != "---" { failed = 3; exit }
NR == 1 { state = 1; if (mode == "put") print; next }
state == 1 && inblock && /^[ \t]/ { if (mode == "get") print; next }
state == 1 && inblock { inblock = 0 }
state == 1 && $0 == "---" {
    if (!found) { failed = 5; exit }
    state = 2
}
state == 1 && !found && /^paths:[ \t]*$/ {
    found = 1
    inblock = 1
    print (mode == "get" ? $0 : ENVIRON["PATHS_BLOCK"])
    next
}
mode == "put" { print }
END {
    if (failed) exit failed
    if (state == 0) exit 3
    if (state == 1) exit 4
}
AWK
)"
readonly FRONTMATTER_AWK

# definitions <root>
#
# Prints every fn and mod name of the .rs files under crates/ and every def
# name of the .py files under crates/ and scripts/, one per line.
definitions() {
    local root="$1"
    local -a py_dirs=()
    (
        cd "$root"
        if [[ -d crates ]]; then
            grep -rhoE --include='*.rs' '\b(fn|mod)[[:space:]]+[A-Za-z_][A-Za-z0-9_]*' crates || [[ $? -eq 1 ]]
            py_dirs+=(crates)
        fi
        [[ -d scripts ]] && py_dirs+=(scripts)
        if [[ ${#py_dirs[@]} -gt 0 ]]; then
            grep -rhoE --include='*.py' '\bdef[[:space:]]+[A-Za-z_][A-Za-z0-9_]*' "${py_dirs[@]}" || [[ $? -eq 1 ]]
        fi
    ) | awk '{ print $2 }'
}

# path_target <span>
#
# Sets TARGET to the root-relative path a span names; returns 1 for a bare file
# name.
path_target() {
    case "$1" in
        crates/* | docs/* | scripts/* | examples/* | schemas/* | DEBT.md*) TARGET="$1" ;;
        tests/*) TARGET="$CRATE_REL/$1" ;;
        */*) TARGET="$CRATE_REL/src/$1" ;;
        *) return 1 ;;
    esac
}

# path_defect <root> <label> <line> <span>
#
# Sets DEFECT to the defect of a cited path, or to "" when it resolves.
path_defect() {
    local root="$1" label="$2" lineno="$3" span="$4"
    DEFECT=""
    if path_target "$span"; then
        [[ -e "$root/$TARGET" ]] \
            || DEFECT="${label}:${lineno}: unresolved Read path '${span}' (looked for ${TARGET})"
    else
        DEFECT="${label}:${lineno}: bare path '${span}'"
    fi
}

# extract <rules>
#
# Prints the citation rows of the rules file.
extract() {
    awk "$EXTRACT_AWK" "$1" \
        || { echo "FATAL: extracting the citations of $1 failed." >&2; return 2; }
}

# frontmatter <get|put> <rules> [block]
#
# get prints the paths block of the rules file's frontmatter; put prints the
# rules file with that block replaced by <block>. Returns 2, with a FATAL line,
# when the file has no frontmatter or the frontmatter has no paths block.
frontmatter() {
    local mode="$1" rules="$2" status=0
    PATHS_BLOCK="${3:-}" awk -v mode="$mode" "$FRONTMATTER_AWK" "$rules" || status=$?
    case "$status" in
        0) return 0 ;;
        3) echo "FATAL: $rules has no frontmatter: its first line is not ---." >&2 ;;
        4) echo "FATAL: the frontmatter of $rules has no closing --- line." >&2 ;;
        5) echo "FATAL: the frontmatter of $rules has no paths: block." >&2 ;;
        *) echo "FATAL: reading the frontmatter of $rules failed." >&2 ;;
    esac
    return 2
}

# paths_block <extracted>
#
# Prints the paths block the Read-clause rows of <extracted> generate.
paths_block() {
    local kind span
    echo "paths:"
    echo "  - \"$CRATE_GLOB\""
    while IFS=$'\t' read -r kind _ span; do
        [[ "$kind" == R ]] || continue
        path_target "$span" || continue
        [[ "$TARGET" == "$CRATE_REL"/* ]] || echo "$TARGET"
    done <<<"$1" | LC_ALL=C sort -u | while IFS= read -r span; do
        echo "  - \"$span\""
    done
}

# scan <root> <rules> <label>
#
# Populates DEFECTS with one line per defect: the rules file's in line order,
# then the allowlist's. Returns 0 when there is none.
scan() {
    local root="$1" rules="$2" label="$3"
    DEFECTS=()

    local defs extracted current generated
    defs="$(definitions "$root")" \
        || { echo "FATAL: indexing the definitions under $root failed." >&2; exit 2; }
    extracted="$(extract "$rules")" || exit 2
    current="$(frontmatter get "$rules")" || exit 2
    generated="$(paths_block "$extracted")" \
        || { echo "FATAL: generating the paths block of $rules failed." >&2; exit 2; }
    [[ "$current" == "$generated" ]] \
        || DEFECTS+=("${label}:1: stale paths frontmatter (run --write-paths)")

    local -A defined=() allowed=() cited=()
    local -a row_names=() row_lines=()
    local name row lineno=0
    while IFS= read -r name; do
        [[ -n "$name" ]] && defined["$name"]=1
    done <<<"$defs"

    if [[ -f "$root/$ALLOWLIST_REL" ]]; then
        while IFS= read -r row || [[ -n "$row" ]]; do
            lineno=$((lineno + 1))
            row="${row%%#*}"
            row="${row#"${row%%[![:space:]]*}"}"
            row="${row%"${row##*[![:space:]]}"}"
            [[ -z "$row" ]] && continue
            allowed["$row"]=1
            row_names+=("$row")
            row_lines+=("$lineno")
        done <"$root/$ALLOWLIST_REL"
    fi

    local kind span
    while IFS=$'\t' read -r kind lineno span; do
        case "$kind" in
            P | R)
                path_defect "$root" "$label" "$lineno" "$span"
                [[ -z "$DEFECT" ]] || DEFECTS+=("$DEFECT")
                ;;
            N)
                cited["$span"]=1
                [[ -n "${defined["$span"]:-}" || -n "${allowed["$span"]:-}" ]] \
                    || DEFECTS+=("${label}:${lineno}: unresolved Pinned-by name '${span}'")
                ;;
        esac
    done <<<"$extracted"

    local i
    for i in "${!row_names[@]}"; do
        name="${row_names[$i]}"
        if [[ -n "${defined["$name"]:-}" || -z "${cited["$name"]:-}" ]]; then
            DEFECTS+=("allowlist:${row_lines[$i]}: stale row '${name}'")
        fi
    done

    [[ ${#DEFECTS[@]} -eq 0 ]]
}

render_failures() {
    local label="$1"
    printf '%s\n' "${DEFECTS[@]}"
    {
        echo ""
        echo "FAIL: ${#DEFECTS[@]} rule anchor defect(s) in ${label} or ${ALLOWLIST_REL}."
        echo "Point a renamed or removed test at its successor (git log -S'<name>'),"
        echo "give a bare file name its directory, and give a cited field or label that"
        echo "is not a fn, mod or def a 'name  # class' row in ${ALLOWLIST_REL}."
        echo "Delete stale rows, and regenerate a stale paths frontmatter with --write-paths."
    } >&2
}

# write_paths <root> <rules> <label>
#
# Writes the generated paths block into the rules file. Returns 1, writing
# nothing, when a Read-clause path does not resolve.
write_paths() {
    local root="$1" rules="$2" label="$3"
    local extracted generated kind lineno span tmp
    local -a dead=()

    extracted="$(extract "$rules")" || exit 2
    frontmatter get "$rules" >/dev/null || exit 2

    while IFS=$'\t' read -r kind lineno span; do
        [[ "$kind" == R ]] || continue
        path_defect "$root" "$label" "$lineno" "$span"
        [[ -z "$DEFECT" ]] || dead+=("$DEFECT")
    done <<<"$extracted"
    if [[ ${#dead[@]} -gt 0 ]]; then
        printf '%s\n' "${dead[@]}"
        echo "FAIL: ${label} not written: ${#dead[@]} Read path(s) do not resolve." >&2
        return 1
    fi

    generated="$(paths_block "$extracted")" \
        || { echo "FATAL: generating the paths block of $rules failed." >&2; exit 2; }
    tmp="$(mktemp "$(dirname "$rules")/.$(basename "$rules").XXXXXX")" \
        || { echo "FATAL: creating a temporary file beside $rules failed." >&2; exit 2; }
    CLEANUP+=("$tmp")
    if ! { cp -p "$rules" "$tmp" && frontmatter put "$rules" "$generated" >"$tmp" \
        && mv -f "$tmp" "$rules"; }; then
        echo "FATAL: writing $rules failed." >&2
        exit 2
    fi
    echo "OK: wrote the paths frontmatter of ${label}."
}

# write_fixture <dir>
write_fixture() {
    local d="$1"
    mkdir -p "$d/$CRATE_REL/src/lp" "$d/$CRATE_REL/tests" "$d/examples/case" \
        "$d/$(dirname "$ALLOWLIST_REL")"

    cat >"$d/$CRATE_REL/src/lp/layout.rs" <<'RUST'
pub mod resolved_module {}

pub fn resolved_fn_name() {}

pub fn promoted_to_a_function() {}
RUST
    cat >"$d/$CRATE_REL/tests/suite.rs" <<'RUST'
#[test]
fn suite_runs() {}
RUST
    cat >"$d/scripts/tool.py" <<'PY'
def resolved_python_def():
    pass
PY
    echo "# Debt register" >"$d/DEBT.md"
    cat >"$d/$ALLOWLIST_REL" <<'TXT'
# fixture allowlist
allowlisted_field  # field
retired_sweep_label  # label
promoted_to_a_function  # field
TXT
    cat >"$d/rules.md" <<'MD'
---
paths:
  - "crates/novomodelo-sddp/**/*.rs"
---

# Fixture rules

Read: `lp/layout.rs` (`resolved_fn_name`, the field `prose_only_name`),
`DEBT.md`, `examples/case`, the glob `tests/*.rs`, the formula `1/|cells|`, the
label `in-code/sweep-label`, the shares `10/20`, and `layout.rs`. Pinned
by `resolved_fn_name`, `Ctx::allowlisted_field`, `resolved_module`,
`resolved_python_def`, `promoted_to_a_function`, `D51` and `tests/suite.rs`.

A contract stated in prose cites `lp/not_scanned.rs` and `not_a_cited_name`
outside any clause, and is unpinned by `unpinned_name`.
Read: `examples/missing_case`.

The record is pinned by the `undefined_regression_test` gate of
`resolved_fn_name`.
MD
    cat >"$d/fresh.md" <<'MD'
---
description: fixture
paths:
  - "crates/novomodelo-sddp/**/*.rs"
  - "scripts/retired.sh"
globs: kept
---

Read: `scripts/tool.py`, `lp/layout.rs` and `DEBT.md`. Pinned by
`resolved_fn_name` (`tests/suite.rs`, `examples/case`) and `DEBT.md`.

Pinned by `resolved_module` (`scripts/pinned_only.sh`).
MD
    cat >"$d/fresh.expected" <<'MD'
---
description: fixture
paths:
  - "crates/novomodelo-sddp/**/*.rs"
  - "DEBT.md"
  - "examples/case"
  - "scripts/tool.py"
globs: kept
---

Read: `scripts/tool.py`, `lp/layout.rs` and `DEBT.md`. Pinned by
`resolved_fn_name` (`tests/suite.rs`, `examples/case`) and `DEBT.md`.

Pinned by `resolved_module` (`scripts/pinned_only.sh`).
MD
}

run_verify() {
    local fixture
    fixture="$(mktemp -d -t rule_anchors_gate.XXXXXX)"
    CLEANUP+=("$fixture")

    write_fixture "$fixture"
    if scan "$fixture" "$fixture/rules.md" "rules.md"; then
        echo "FAIL: --verify scan reported nothing against the fixture."
        return 1
    fi

    local expected actual
    local -a dead_read_paths=(
        "rules.md:10: bare path 'layout.rs'"
        "rules.md:16: unresolved Read path 'examples/missing_case' (looked for examples/missing_case)"
    )
    expected="$(printf '%s\n' \
        "rules.md:1: stale paths frontmatter (run --write-paths)" \
        "${dead_read_paths[@]}" \
        "rules.md:18: unresolved Pinned-by name 'undefined_regression_test'" \
        "allowlist:3: stale row 'retired_sweep_label'" \
        "allowlist:4: stale row 'promoted_to_a_function'")"
    actual="$(printf '%s\n' "${DEFECTS[@]}")"

    if [[ "$actual" != "$expected" ]]; then
        echo "FAIL: --verify:"
        diff <(printf '%s\n' "$expected") <(printf '%s\n' "$actual") || true
        return 1
    fi

    local status=0 refused
    cp "$fixture/rules.md" "$fixture/rules.before"
    refused="$(write_paths "$fixture" "$fixture/rules.md" "rules.md" 2>/dev/null)" || status=$?
    if [[ $status -ne 1 || "$refused" != "$(printf '%s\n' "${dead_read_paths[@]}")" ]] \
        || ! cmp -s "$fixture/rules.md" "$fixture/rules.before"; then
        echo "FAIL: --verify: --write-paths exited $status on rules.md, reporting:"
        printf '%s\n' "$refused"
        echo "Expected 1, the dead Read paths and the file unchanged."
        return 1
    fi

    local run
    for run in 1 2; do
        status=0
        (write_paths "$fixture" "$fixture/fresh.md" "fresh.md") >/dev/null 2>&1 || status=$?
        if [[ $status -ne 0 ]] || ! cmp -s "$fixture/fresh.md" "$fixture/fresh.expected"; then
            echo "FAIL: --verify: --write-paths run $run on fresh.md exited $status:"
            diff "$fixture/fresh.expected" "$fixture/fresh.md" || true
            return 1
        fi
    done

    echo "OK: --verify passed (6 defects reported, no negative; --write-paths refused dead"
    echo "Read paths and rewrote a stale paths block to the same text twice)."
    return 0
}

usage() {
    {
        echo "Usage: $0 [--verify | --write-paths] [--rules FILE] [--root DIR]"
        echo ""
        echo "  (no args)      Check the citations and the paths frontmatter of $RULES_REL."
        echo "  --rules FILE   The rules file (default: <root>/$RULES_REL)."
        echo "  --root DIR     The tree the citations resolve against (default: the repository root)."
        echo "  --write-paths  Write the generated paths block into the rules file's frontmatter."
        echo "  --verify       Run the self-test against a synthetic fixture; takes no other option."
    } >&2
    exit 2
}

mode=check
rules=""
root=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify) [[ $mode != write ]] || usage; mode=verify; shift ;;
        --write-paths) [[ $mode != verify ]] || usage; mode=write; shift ;;
        --rules) [[ $# -ge 2 && -n "$2" ]] || usage; rules="$2"; shift 2 ;;
        --root) [[ $# -ge 2 && -n "$2" ]] || usage; root="$2"; shift 2 ;;
        *) usage ;;
    esac
done

if [[ $mode == verify ]]; then
    [[ -z "$rules" && -z "$root" ]] || usage
    run_verify
    exit
fi

root="${root:-$REPO_ROOT}"
[[ -d "$root" ]] || { echo "FATAL: root directory not found: $root" >&2; exit 2; }
root="$(cd "$root" && pwd)"
rules="${rules:-$root/$RULES_REL}"
[[ -f "$rules" ]] || { echo "FATAL: rules file not found: $rules" >&2; exit 2; }
label="${rules#"$root"/}"

if [[ $mode == write ]]; then
    write_paths "$root" "$rules" "$label"
    exit
fi

if scan "$root" "$rules" "$label"; then
    echo "OK: every Read path, Pinned-by name and allowlist row of ${label} resolves, and"
    echo "its paths frontmatter is the generated one."
    exit 0
fi
render_failures "$label"
exit 1
