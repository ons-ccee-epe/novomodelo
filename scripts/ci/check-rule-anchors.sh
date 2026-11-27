#!/usr/bin/env bash
#
# check-rule-anchors.sh — the code citations of a rules file resolve.
#
# The contracts of .claude/rules/sddp.md name the code that holds them in
# Read clauses (paths) and Pinned-by passages (paths and test names). A
# citation that no longer resolves makes a contract look pinned by code that
# does not exist. The gate fails on every cited path that does not resolve,
# every bare file name, every Pinned-by name that is neither defined nor
# allowlisted, and every allowlist row that exempts nothing.
#
# Usage: check-rule-anchors.sh [--verify] [--rules FILE] [--root DIR]
#   --root   the tree to resolve against; default: the repository root.
#   --rules  the rules file; default: <root>/.claude/rules/sddp.md.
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
# Allowlist: scripts/ci/rule-anchors-allowlist.txt under <root>, one
#   name  # class
# row per Pinned-by name that is not a fn, mod or def (a field, a label). A row
# is stale when its name resolves or no Pinned-by passage cites it. A renamed
# or removed test never gets a row: point the citation at its successor.
#
# --verify writes a fixture tree and rules file under $TMPDIR holding every
# resolution kind, a Pinned-by marker split across lines, the defect kinds (a
# bare path, an unresolved path in a mid-paragraph Read line, an unresolved
# name in a lowercase pinned-by passage, a stale row of each kind) and spans
# that must not be reported (a formula, a label and a glob, a name before the
# passage, a path outside any clause, a name after "unpinned by"), and fails
# unless exactly the expected defects are reported. The fixture is always
# removed.
#
# Exit codes:
#   0 — Pass (or --verify succeeded).
#   1 — Fail: at least one defect (or --verify misreported).
#   2 — Script error (bad invocation, rules file or root missing).

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly REPO_ROOT

readonly RULES_REL=".claude/rules/sddp.md"
readonly ALLOWLIST_REL="scripts/ci/rule-anchors-allowlist.txt"
readonly CRATE_REL="crates/novomodelo-sddp"

# Emits one "P<TAB>line<TAB>span" row per path and one "N<TAB>line<TAB>name"
# row per name, in file order; line is the line of the span's opening backtick.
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
        if (is_path(span)) print "P\t" ln "\t" span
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

# scan <root> <rules> <label>
#
# Populates DEFECTS with one line per defect: the rules file's in line order,
# then the allowlist's. Returns 0 when there is none.
scan() {
    local root="$1" rules="$2" label="$3"
    DEFECTS=()

    local defs extracted
    defs="$(definitions "$root")" \
        || { echo "FATAL: indexing the definitions under $root failed." >&2; exit 2; }
    extracted="$(awk "$EXTRACT_AWK" "$rules")" \
        || { echo "FATAL: extracting the citations of $rules failed." >&2; exit 2; }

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
            P)
                if path_target "$span"; then
                    [[ -e "$root/$TARGET" ]] \
                        || DEFECTS+=("${label}:${lineno}: unresolved Read path '${span}' (looked for ${TARGET})")
                else
                    DEFECTS+=("${label}:${lineno}: bare path '${span}'")
                fi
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
        echo "Delete stale rows."
    } >&2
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
}

run_verify() {
    local fixture
    fixture="$(mktemp -d -t rule_anchors_gate.XXXXXX)"
    # shellcheck disable=SC2064
    trap "rm -rf '${fixture}'" EXIT

    write_fixture "$fixture"
    if scan "$fixture" "$fixture/rules.md" "rules.md"; then
        echo "FAIL: --verify scan reported nothing against the fixture."
        return 1
    fi

    local expected actual
    expected="$(printf '%s\n' \
        "rules.md:5: bare path 'layout.rs'" \
        "rules.md:11: unresolved Read path 'examples/missing_case' (looked for examples/missing_case)" \
        "rules.md:13: unresolved Pinned-by name 'undefined_regression_test'" \
        "allowlist:3: stale row 'retired_sweep_label'" \
        "allowlist:4: stale row 'promoted_to_a_function'")"
    actual="$(printf '%s\n' "${DEFECTS[@]}")"

    if [[ "$actual" != "$expected" ]]; then
        echo "FAIL: --verify:"
        diff <(printf '%s\n' "$expected") <(printf '%s\n' "$actual") || true
        return 1
    fi

    echo "OK: --verify passed (5 defects reported, no negative)."
    return 0
}

usage() {
    {
        echo "Usage: $0 [--verify] [--rules FILE] [--root DIR]"
        echo ""
        echo "  (no args)     Check the citations of $RULES_REL against the repository."
        echo "  --rules FILE  The rules file to check (default: <root>/$RULES_REL)."
        echo "  --root DIR    The tree the citations resolve against (default: the repository root)."
        echo "  --verify      Run the self-test against a synthetic fixture; takes no other option."
    } >&2
    exit 2
}

verify=0
rules=""
root=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify) verify=1; shift ;;
        --rules) [[ $# -ge 2 && -n "$2" ]] || usage; rules="$2"; shift 2 ;;
        --root) [[ $# -ge 2 && -n "$2" ]] || usage; root="$2"; shift 2 ;;
        *) usage ;;
    esac
done

if [[ $verify -eq 1 ]]; then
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

if scan "$root" "$rules" "$label"; then
    echo "OK: every Read path, Pinned-by name and allowlist row of ${label} resolves."
    exit 0
fi
render_failures "$label"
exit 1
