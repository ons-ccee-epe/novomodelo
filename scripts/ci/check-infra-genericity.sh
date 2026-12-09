#!/usr/bin/env bash
#
# check-infra-genericity.sh — algorithm-specific vocabulary in the production
# code of the infrastructure crates:
#
#   novomodelo-core, novomodelo-io, novomodelo-solver, novomodelo-stochastic, novomodelo-comm
#
# A hit, matched without regard to case:
#   * an identifier or word with an `sddp`, `benders` or `cut` segment, a
#     segment being delimited by `_`, punctuation or the ends of the word
#     (`cut_stats`, `CUT_FIELD_INTERCEPT`, `SDDP`, `cut-off`; not `cuts_active`,
#     `execution`, `shortcut`);
#   * an identifier holding `CutSync`, `CutSelection` or `MetadataCuts`;
#   * the phrases `cutting-plane`, `cutting.plane` and `outer approximation`.
#
# Production code: every .rs file under the crates' src/ whose name does not
# contain "test", up to its first column-0 `#[cfg(test)]` line. Known
# limitation: the boundary assumes the test module is a tail block, so an
# indented `#[cfg(test)]` item does not end the scan and a
# `#[cfg(all(test, ...))]` tail is scanned.
#
# Allowlist: scripts/ci/infra-genericity-allowlist.txt, one
#   `path::token  # class` row per name a user-facing contract or a public API
#   fixes. A hit is exempt when its path and token equal the row's. A row that
#   exempts no hit fails the gate.
#
# `--verify` writes a fixture tree with a hit of every kind, lines that must not
# be reported (a non-segment match, a test file, the cfg(test) tail, another
# crate, an allowlisted token) and a stale row, and fails unless
# exactly the expected hits and the stale row are reported. The fixture lives
# under $TMPDIR and is always removed.
#
# Exit codes:
#   0 — Pass (or --verify succeeded).
#   1 — Fail: an unexempted hit or a stale row (or --verify misreported).
#   2 — Bad invocation.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
readonly REPO_ROOT

readonly ALLOWLIST_REL="scripts/ci/infra-genericity-allowlist.txt"
readonly SCAN_DIRS=(
    crates/novomodelo-core/src
    crates/novomodelo-io/src
    crates/novomodelo-solver/src
    crates/novomodelo-stochastic/src
    crates/novomodelo-comm/src
)

CLEANUP=()
cleanup() {
    [[ ${#CLEANUP[@]} -eq 0 ]] || rm -rf -- "${CLEANUP[@]}"
}
trap cleanup EXIT

# Prints "<lineno> <token>" per hit in the production lines of a file.
HIT_AWK="$(cat <<'AWK'
/^#\[cfg\(test\)\]/ { exit }
{ n = NR; s = $0; p = s; lp = tolower(p)
  while (match(lp, /cutting[-.]plane|outer approximation/)) {
    print n, substr(p, RSTART, RLENGTH)
    p = substr(p, RSTART + RLENGTH); lp = substr(lp, RSTART + RLENGTH)
  }
  while (match(s, /[[:alnum:]_]+/)) {
    w = substr(s, RSTART, RLENGTH); s = substr(s, RSTART + RLENGTH); lw = tolower(w)
    if (lw ~ /(^|_)(sddp|benders|cut)(_|$)/ || lw ~ /cutsync|cutselection|metadatacuts/) print n, w
  }
}
AWK
)"
readonly HIT_AWK

# scan_root <root>
#
# Populates HITS (`path:line: token`, path relative to <root>) and STALE
# (allowlist rows that exempt no hit). Returns 0 when both are empty.
scan_root() {
    local root="$1"
    HITS=()
    STALE=()

    local -A rows=() used=()
    local row key
    if [[ -f "$root/$ALLOWLIST_REL" ]]; then
        while IFS= read -r row; do
            row="${row%%#*}"
            row="${row#"${row%%[![:space:]]*}"}"
            row="${row%"${row##*[![:space:]]}"}"
            [[ -z "$row" ]] && continue
            rows["$row"]=1
        done <"$root/$ALLOWLIST_REL"
    fi

    local rel lineno token
    while IFS= read -r -d '' rel; do
        [[ "${rel##*/}" == *test* ]] && continue
        while read -r lineno token; do
            key="${rel}::${token}"
            if [[ -n "${rows["$key"]:-}" ]]; then
                used["$key"]=1
                continue
            fi
            HITS+=("${rel}:${lineno}: ${token}")
        done < <(awk "$HIT_AWK" "$root/$rel")
    done < <(cd "$root" && find "${SCAN_DIRS[@]}" -type f -name '*.rs' -print0 | sort -z)

    for key in "${!rows[@]}"; do
        [[ -n "${used["$key"]:-}" ]] || STALE+=("$key")
    done

    [[ ${#HITS[@]} -eq 0 && ${#STALE[@]} -eq 0 ]]
}

render_failures() {
    local line
    if [[ ${#HITS[@]} -gt 0 ]]; then
        echo "FAIL: algorithm-specific vocabulary in infrastructure production code:"
        echo ""
        for line in "${HITS[@]}"; do
            echo "  $line"
        done
        echo ""
        echo "Rename the identifier or move it to novomodelo-sddp (or another"
        echo "algorithm-specific crate). A name a user-facing contract or a public"
        echo "API fixes gets a 'path::token  # class' row in ${ALLOWLIST_REL}."
    fi
    if [[ ${#STALE[@]} -gt 0 ]]; then
        [[ ${#HITS[@]} -gt 0 ]] && echo ""
        echo "FAIL: ${ALLOWLIST_REL} rows that exempt no hit:"
        echo ""
        while IFS= read -r line; do
            echo "  $line"
        done < <(printf '%s\n' "${STALE[@]}" | sort)
        echo ""
        echo "Delete them."
    fi
}

# write_fixture <dir>
write_fixture() {
    local d="$1"
    mkdir -p "$d/crates/novomodelo-core/src" "$d/crates/novomodelo-io/src/output" \
        "$d/crates/novomodelo-solver/src" "$d/crates/novomodelo-stochastic/src" \
        "$d/crates/novomodelo-comm/src" "$d/crates/novomodelo-sddp/src" \
        "$d/$(dirname "$ALLOWLIST_REL")"

    cat >"$d/crates/novomodelo-core/src/lib.rs" <<'RUST'
//! Solves each SDDP stage.
pub struct Stats { pub cut_stats: u32, pub cuts_active: u32 }
pub const CUT_FIELD_INTERCEPT: &str = "intercept";
fn execution(shortcut: u32) -> u32 { shortcut }
/// A Benders bound from a cutting-plane model, by outer approximation.
pub struct CutSyncBuffer;

#[cfg(test)]
mod tests {
    fn sddp_case() {}
}
RUST
    cat >"$d/crates/novomodelo-io/src/output/mod.rs" <<'RUST'
pub fn write(cut_selection: &str) {}
    #[cfg(test)]
    fn probe() {}
pub fn read(cut_stats: usize) {}
RUST
    cat >"$d/crates/novomodelo-solver/src/basis_tests.rs" <<'RUST'
fn cut_row() {}
RUST
    cat >"$d/crates/novomodelo-sddp/src/lib.rs" <<'RUST'
pub struct CutPool { cut_count: usize }
RUST
    cat >"$d/$ALLOWLIST_REL" <<'TXT'
# fixture allowlist
crates/novomodelo-core/src/lib.rs::cut_stats  # contract
crates/novomodelo-io/src/output/mod.rs::cut_offsets  # internal
TXT
}

run_verify() {
    local fixture
    fixture="$(mktemp -d -t infra_genericity_gate.XXXXXX)"
    CLEANUP+=("$fixture")

    write_fixture "$fixture"
    if scan_root "$fixture"; then
        echo "FAIL: --verify scan reported nothing against the fixture."
        return 1
    fi

    local core="crates/novomodelo-core/src/lib.rs"
    local expected_hits actual_hits expected_stale actual_stale
    expected_hits="$(printf '%s\n' \
        "$core:1: SDDP" \
        "$core:3: CUT_FIELD_INTERCEPT" \
        "$core:5: Benders" \
        "$core:5: cutting-plane" \
        "$core:5: outer approximation" \
        "$core:6: CutSyncBuffer" \
        "crates/novomodelo-io/src/output/mod.rs:1: cut_selection" \
        "crates/novomodelo-io/src/output/mod.rs:4: cut_stats" | sort)"
    actual_hits="$(printf '%s\n' "${HITS[@]}" | sort)"
    expected_stale="crates/novomodelo-io/src/output/mod.rs::cut_offsets"
    actual_stale="$(printf '%s\n' "${STALE[@]}" | sort)"

    if [[ "$actual_hits" != "$expected_hits" || "$actual_stale" != "$expected_stale" ]]; then
        echo "FAIL: --verify:"
        diff <(printf 'hit %s\n' "$expected_hits"; printf 'stale %s\n' "$expected_stale") \
            <(printf 'hit %s\n' "$actual_hits"; printf 'stale %s\n' "$actual_stale") || true
        return 1
    fi

    echo "OK: --verify passed (${#HITS[@]} hits and ${#STALE[@]} stale row reported, no negative)."
    return 0
}

case "${1:-}" in
    --verify)
        run_verify
        ;;
    '')
        if scan_root "$REPO_ROOT"; then
            echo "OK: no algorithm-specific vocabulary found in infrastructure crates."
            exit 0
        fi
        render_failures
        exit 1
        ;;
    *)
        echo "Usage: $0 [--verify]" >&2
        echo "" >&2
        echo "  (no args)  Scan the infrastructure crates' production code." >&2
        echo "  --verify   Run the self-test against a synthetic fixture." >&2
        exit 2
        ;;
esac
