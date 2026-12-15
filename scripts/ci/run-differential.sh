#!/usr/bin/env bash
#
# run-differential.sh — compare what two commits compute.
#
# Three layers are compared: the stage-LP template facts of every committed deck,
# the parity hashes of the golden cases under HiGHS and under CLP, and the CLI
# outputs of the golden cases and examples/4ree under HiGHS. With --all-decks the
# CLI layer runs every committed deck instead: each directory with a config.json
# directly under examples/deterministic and crates/novomodelo-sddp/tests/fixtures,
# plus examples/1dtoy and examples/4ree, as each tree has them. Under --all-decks a
# deck whose `novomodelo run` fails in a tree does not stop the others: its outputs
# are dropped from both trees and a cli-failed-<tree>-exit-<code> marker left in the
# failing tree surfaces as a finding naming the deck and the exit code. Without
# --all-decks a failing deck aborts the run as a failed cli-run phase. The report's
# outputs row cites how many decks ran in both trees.
#
# Usage: run-differential.sh --base REV --head REV [--out DIR] [--remap FILE]
#                           [--synthetic-fact-change] [--all-decks]
#
# The base tree is the merge base of the two revisions. Each tree is checked out
# as a detached worktree under <out>/worktrees/, its submodules cloned from this
# repository's .git/modules with a URL rewrite given on the command line only (no
# network, no git configuration written), and built in its own directory, with
# the toolchain its rust-toolchain.toml pins, into <out>/target-<tree>. Before
# any build, the head's emitter test is copied over the base, so both trees
# write one format; each tree builds its own tests/common/ helpers against its
# own API. A base that lacks a helper the emitter calls, or a test-support API
# it uses, receives the head's file from an `overlay <path>` line in the head's
# scripts/ci/differential-remap.txt: every path the head's
# differential_compare.py --list-overlays prints is copied over the base too.
# Each tree's artifacts go to <out>/<tree>, the head's differential_compare.py
# compares them into <out>/report, and <out>/report/environment.txt records the
# two commits, the remap declaration read, the paths copied over the base, each
# tree's toolchain, the interpreter and the time of each phase.
#
# --remap FILE reads the remap declaration from FILE instead of the head's
# scripts/ci/differential-remap.txt, both to list the overlays and to compare,
# so a declaration can be tried before it is committed.
#
# --synthetic-fact-change raises the cost of thermal 0 of examples/1dtoy in the
# head from 5.0 to 6.0: a known fact change the comparison must report.
#
# <out> defaults to target/differential. A run first removes the worktrees and
# artifacts an earlier run left in <out>, so a rerun after an interrupted run ends
# like a clean one; the target directories are kept for cargo to reuse. On exit,
# after a failure or a signal too, the run removes the worktrees it created. A
# signal sent to this process alone takes effect when the running command ends.
#
# Needs git, cargo, rustc and the interpreter DIFFERENTIAL_PYTHON names (default
# python3), which must import pyarrow. CARGO_BUILD_JOBS defaults to 6.
#
# Exit codes:
#   0 — the comparator found no difference.
#   1 — the comparator found a difference, or a layer compared nothing, or, under
#       --all-decks, a CLI deck failed to run.
#   2 — bad invocation, a missing tool, an invalid remap declaration or a
#       declared overlay that is not a file of the head, a failed phase (named
#       on stderr and in environment.txt; without --all-decks a failing CLI deck
#       is one), or the comparator's own exit 2.
#   129, 130, 143 — interrupted by SIGHUP, SIGINT or SIGTERM.

# shellcheck disable=SC2329 # the exit path is reached through traps
set -euo pipefail

readonly USAGE="usage: $0 --base REV --head REV [--out DIR] [--remap FILE] [--synthetic-fact-change] [--all-decks]"
readonly TREES=(base head)
readonly OVERLAYS=(crates/novomodelo-sddp/tests/template_facts_emit.rs)
readonly CLI_DECKS=(
    examples/deterministic/d06-fpha-variable-head
    examples/deterministic/d15-non-controllable-source
    examples/deterministic/d30-multi-resolution-monthly-quarterly
    examples/deterministic/d34-anticipated-varying-blocks
    examples/deterministic/d41-energy-contracts
    examples/4ree
)
# --all-decks: every directory with a config.json directly under a scanned directory,
# plus the single decks.
readonly DECK_SCAN_DIRS=(examples/deterministic crates/novomodelo-sddp/tests/fixtures)
readonly DECK_DIRS=(examples/1dtoy examples/4ree)
# The thread count picks the execution path, so both trees must run with the same one.
readonly CLI_THREADS=2
readonly EMITTER=(--locked -p novomodelo-sddp --test template_facts_emit)
readonly HIGHS_FEATURES=(--features test-support)
readonly CLP_FEATURES=(--no-default-features --features "clp test-support")
readonly PARITY_EMITTER=emit_parity_hashes_of_the_golden_cases
readonly SYNTHETIC_THERMALS=examples/1dtoy/system/thermals.json
readonly OUT_MARKER=.run-differential

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
readonly ROOT

refuse() {
    echo "ERROR: $*" >&2
    exit 2
}

base_rev=""
head_rev=""
out="$ROOT/target/differential"
remap=""
synthetic=no
all_decks=no
while [[ $# -gt 0 ]]; do
    case "$1" in
        --base)
            [[ $# -ge 2 ]] || refuse "--base needs a revision ($USAGE)"
            base_rev="$2"
            shift 2
            ;;
        --head)
            [[ $# -ge 2 ]] || refuse "--head needs a revision ($USAGE)"
            head_rev="$2"
            shift 2
            ;;
        --out)
            [[ $# -ge 2 && -n "$2" ]] || refuse "--out needs a directory ($USAGE)"
            out="$2"
            shift 2
            ;;
        --remap)
            [[ $# -ge 2 && -n "$2" ]] || refuse "--remap needs a file ($USAGE)"
            remap="$2"
            shift 2
            ;;
        --synthetic-fact-change)
            synthetic=yes
            shift
            ;;
        --all-decks)
            all_decks=yes
            shift
            ;;
        *) refuse "unknown argument '$1' ($USAGE)" ;;
    esac
done
[[ -n "$base_rev" && -n "$head_rev" ]] || refuse "--base and --head are required ($USAGE)"

REMAP_ARGS=()
REMAP_SOURCE="scripts/ci/differential-remap.txt of the head"
if [[ -n "$remap" ]]; then
    [[ -f "$remap" ]] || refuse "--remap $remap is not a file"
    remap="$(cd "$(dirname -- "$remap")" && pwd -P)/$(basename -- "$remap")"
    REMAP_ARGS=(--remap "$remap")
    REMAP_SOURCE="$remap (--remap, in place of the head's scripts/ci/differential-remap.txt)"
fi
readonly REMAP_ARGS REMAP_SOURCE

PY="${DIFFERENTIAL_PYTHON:-python3}"
readonly PY
for tool in git cargo rustc "$PY"; do
    command -v "$tool" >/dev/null 2>&1 || refuse "'$tool' not found"
done
"$PY" -c 'import pyarrow.parquet' >/dev/null 2>&1 \
    || refuse "$PY cannot import pyarrow, which the comparator needs (set DIFFERENTIAL_PYTHON)"
PY_VERSION="$("$PY" --version 2>&1)"
readonly PY_VERSION
export CARGO_BUILD_JOBS="${CARGO_BUILD_JOBS:-6}"

resolve_commit() {
    git -C "$ROOT" rev-parse --verify --quiet "$1^{commit}" || refuse "'$1' is not a commit"
}

head_sha="$(resolve_commit "$head_rev")"
base_tip="$(resolve_commit "$base_rev")"
base_sha="$(git -C "$ROOT" merge-base "$base_tip" "$head_sha")" \
    || refuse "'$base_rev' and '$head_rev' have no merge base"
COMMON_GIT_DIR="$(git -C "$ROOT" rev-parse --path-format=absolute --git-common-dir)"
readonly head_sha base_sha COMMON_GIT_DIR

[[ ! -e "$out" || -d "$out" ]] || refuse "--out $out is not a directory"
if [[ -d "$out" && ! -e "$out/$OUT_MARKER" && -n "$(ls -A "$out")" ]]; then
    refuse "--out $out is not empty and holds no $OUT_MARKER, so no earlier run wrote it"
fi
mkdir -p "$out" || refuse "cannot create --out $out"
OUT="$(cd "$out" && pwd -P)"
readonly OUT
readonly REPORT="$OUT/report"
touch "$OUT/$OUT_MARKER"

declare -A SHA=([base]="$base_sha" [head]="$head_sha")
declare -A WT=([base]="$OUT/worktrees/base" [head]="$OUT/worktrees/head")
readonly SHA WT

created=()
overlaid=()
toolchains=()
cli_failures=()
phase_times=()
phase=""
phase_tree=""
phase_started=0
compare_status=""
interrupted=""

begin_phase() {
    phase="$1"
    phase_tree="${2:-}"
    phase_started=$SECONDS
    echo "=== $phase${phase_tree:+ ($phase_tree)}"
}

end_phase() {
    phase_times+=("phase ${phase_tree:+$phase_tree }$phase: $((SECONDS - phase_started)) s")
    phase=""
    phase_tree=""
}

current_phase() {
    if [[ -z "$phase" ]]; then
        echo "the script"
    else
        echo "phase $phase${phase_tree:+ of the $phase_tree tree} (after $((SECONDS - phase_started)) s)"
    fi
}

remove_worktree() {
    local path="$1" registered
    registered="$(git -C "$ROOT" worktree list --porcelain)" || return 1
    if grep -Fxq "worktree $path" <<<"$registered"; then
        git -C "$ROOT" worktree remove --force --force "$path" || return 1
    fi
    rm -rf "$path"
}

write_environment() {
    local tmp="$REPORT/environment.txt.tmp"
    mkdir -p "$REPORT"
    {
        echo "base: $base_sha (merge base of $base_rev and $head_rev)"
        echo "head: $head_sha ($head_rev)"
        echo "synthetic fact change: $synthetic"
        echo "all decks in the CLI layer: $all_decks"
        echo "remap declaration: $REMAP_SOURCE"
        if [[ ${#overlaid[@]} -gt 0 ]]; then
            printf 'base overlay: %s\n' "${overlaid[@]}"
        fi
        if [[ ${#toolchains[@]} -gt 0 ]]; then
            printf '%s\n' "${toolchains[@]}"
        fi
        echo "$PY --version: $PY_VERSION"
        echo "CARGO_BUILD_JOBS: $CARGO_BUILD_JOBS"
        if [[ ${#phase_times[@]} -gt 0 ]]; then
            printf '%s\n' "${phase_times[@]}"
        fi
        echo "total: $SECONDS s"
        echo "outcome: $1"
    } >"$tmp"
    mv -f "$tmp" "$REPORT/environment.txt"
}

is_build_phase() {
    [[ "$1" == emitter-build-* || "$1" == cli-build ]]
}

explain_base_build_failure() {
    echo "The base was built with these head files copied over it:"
    printf '  %s\n' "${overlaid[@]}"
    echo "A change that breaks the test-support API the emitter uses declares each other head file"
    echo "the base needs with an 'overlay <path>' line in scripts/ci/differential-remap.txt of the head."
}

on_signal() {
    interrupted="$1"
    exit "$2"
}

on_exit() {
    local status=$? outcome path
    trap '' INT TERM HUP
    if [[ -n "$compare_status" ]]; then
        status="$compare_status"
        outcome="the comparator exited with $status"
    elif [[ -n "$interrupted" ]]; then
        outcome="$interrupted during $(current_phase)"
        echo "INTERRUPTED: $outcome" >&2
    else
        outcome="$(current_phase) failed with status $status"
        echo "FAIL: $outcome" >&2
        if [[ "$phase_tree" == base ]] && is_build_phase "$phase"; then
            explain_base_build_failure >&2
        fi
        status=2
    fi
    write_environment "$outcome" || echo "WARN: cannot write $REPORT/environment.txt" >&2
    for path in "${created[@]}"; do
        remove_worktree "$path" \
            || echo "WARN: cannot remove the worktree $path; run git worktree remove --force --force $path" >&2
    done
    echo "report: $REPORT" >&2
    exit "$status"
}

record_toolchain() {
    local tree="$1" rustc_version cargo_version
    rustc_version="$(cd "${WT[$tree]}" && rustc -V)"
    cargo_version="$(cd "${WT[$tree]}" && cargo -V)"
    toolchains+=("$tree rustc -V: $rustc_version" "$tree cargo -V: $cargo_version")
}

# The rewrite rides on the command line: a linked worktree shares .git/config with
# the main checkout, so a written rewrite would change the developer's.
init_submodules() {
    local wt="$1" key name url
    local -a rewrites=()
    [[ -f "$wt/.gitmodules" ]] || return 0
    while read -r key _; do
        name="${key#submodule.}"
        name="${name%.path}"
        url="$(git config -f "$wt/.gitmodules" --get "submodule.$name.url")"
        if [[ ! -d "$COMMON_GIT_DIR/modules/$name" ]]; then
            echo "ERROR: submodule $name has no repository under $COMMON_GIT_DIR/modules" >&2
            return 1
        fi
        rewrites+=(-c "url.$COMMON_GIT_DIR/modules/$name.insteadOf=$url")
    done < <(git config -f "$wt/.gitmodules" --get-regexp '^submodule\..*\.path$')
    git -C "$wt" "${rewrites[@]}" -c protocol.allow=never -c protocol.file.allow=always \
        submodule update --init --recursive
}

is_listed() {
    local needle="$1" item
    shift
    for item in "$@"; do
        [[ "$item" == "$needle" ]] && return 0
    done
    return 1
}

overlay_base() {
    local listing path
    local -a paths=("${OVERLAYS[@]}")
    listing="$("$PY" "${WT[head]}/scripts/ci/differential_compare.py" --list-overlays "${REMAP_ARGS[@]}")" \
        || refuse "the head's differential_compare.py refused the remap declaration in $REMAP_SOURCE"
    if [[ -n "$listing" ]]; then
        while IFS= read -r path; do
            [[ -f "${WT[head]}/$path" ]] \
                || refuse "the overlay '$path' declared in $REMAP_SOURCE is not a file of the head tree"
            is_listed "$path" "${paths[@]}" || paths+=("$path")
        done <<<"$listing"
    fi
    for path in "${paths[@]}"; do
        mkdir -p "$(dirname "${WT[base]}/$path")"
        cp "${WT[head]}/$path" "${WT[base]}/$path"
        overlaid+=("$path")
    done
}

raise_synthetic_thermal_cost() {
    "$PY" - "${WT[head]}/$SYNTHETIC_THERMALS" <<'PYTHON'
import json
import sys

path = sys.argv[1]
with open(path, encoding="utf-8") as f:
    doc = json.load(f)
thermals = [t for t in doc["thermals"] if t["id"] == 0]
if len(thermals) != 1 or thermals[0]["cost_per_mwh"] != 5.0:
    sys.exit(f"{path}: expected one thermal with id 0 and cost_per_mwh 5.0")
thermals[0]["cost_per_mwh"] = 6.0
with open(path, "w", encoding="utf-8") as f:
    json.dump(doc, f, indent=2)
    f.write("\n")
PYTHON
}

# Runs cargo in the tree's own directory, where rustup reads its rust-toolchain.toml.
tree_cargo() {
    local tree="$1"
    shift
    (cd "${WT[$tree]}" && CARGO_TARGET_DIR="$OUT/target-$tree" cargo "$@")
}

expect_written() {
    compgen -G "$1" >/dev/null || {
        echo "ERROR: the emitter wrote nothing matching $1" >&2
        return 1
    }
}

run_emitter() {
    local tree="$1" backend="$2"
    shift 2
    local -a features=("$@") filter=()
    [[ "$backend" == highs ]] || filter=(--exact "$PARITY_EMITTER")
    begin_phase "emitter-build-$backend" "$tree"
    tree_cargo "$tree" test "${EMITTER[@]}" "${features[@]}" --no-run
    end_phase
    begin_phase "emitter-run-$backend" "$tree"
    NOVOMODELO_DIFFERENTIAL_OUT="$OUT/$tree" \
        tree_cargo "$tree" test "${EMITTER[@]}" "${features[@]}" -- --ignored "${filter[@]}"
    if [[ "$backend" == highs ]]; then
        expect_written "$OUT/$tree/facts/*.txt"
    fi
    expect_written "$OUT/$tree/parity/$backend/*.sha256"
    end_phase
}

# The decks the CLI layer runs in a tree, one per line: the fixed list, or with
# --all-decks every committed deck of the tree, sorted.
cli_decks() {
    local tree="$1" deck
    if [[ "$all_decks" == no ]]; then
        printf '%s\n' "${CLI_DECKS[@]}"
        return
    fi
    (
        cd "${WT[$tree]}"
        find "${DECK_SCAN_DIRS[@]}" -mindepth 2 -maxdepth 2 -type f -name config.json | sed 's|/config\.json$||'
        for deck in "${DECK_DIRS[@]}"; do
            if [[ -f "$deck/config.json" ]]; then
                echo "$deck"
            fi
        done
    ) | LC_ALL=C sort
}

run_cli() {
    local tree="$1" deck copy code listing
    local -a decks=() run
    listing="$(cli_decks "$tree")"
    [[ -z "$listing" ]] || mapfile -t decks <<<"$listing"
    begin_phase cli-build "$tree"
    tree_cargo "$tree" build --locked --release -p novomodelo-cli
    end_phase
    begin_phase cli-run "$tree"
    : >"$OUT/cli-decks-$tree.txt"
    for deck in "${decks[@]}"; do
        # One copy path for both trees, so no output can differ by the path it records.
        copy="$OUT/case/$deck"
        rm -rf "$OUT/case"
        mkdir -p "$(dirname "$copy")"
        cp -R "${WT[$tree]}/$deck" "$copy"
        echo "--- novomodelo run $deck"
        run=("$OUT/target-$tree/release/novomodelo" run "$copy"
            --threads "$CLI_THREADS" --quiet --output "$OUT/$tree/outputs/$deck")
        code=0
        if [[ "$all_decks" == yes ]]; then
            "${run[@]}" || code=$?
        else
            "${run[@]}"
        fi
        if [[ "$code" -eq 0 ]]; then
            echo "$deck" >>"$OUT/cli-decks-$tree.txt"
        else
            echo "FAIL: novomodelo run $deck exited with $code in the $tree tree" >&2
            cli_failures+=("$tree $deck $code")
        fi
    done
    rm -rf "$OUT/case"
    end_phase
}

# A deck that failed in one tree has outputs in the other that would only add noise:
# drop the deck from both trees, and leave in the failing one a marker the comparator
# reports as a file only in that tree, with the deck in its path and the exit code in
# its name.
settle_cli_failures() {
    local failure tree deck code
    for failure in "${cli_failures[@]}"; do
        read -r _ deck _ <<<"$failure"
        rm -rf "$OUT/base/outputs/$deck" "$OUT/head/outputs/$deck"
    done
    for failure in "${cli_failures[@]}"; do
        read -r tree deck code <<<"$failure"
        mkdir -p "$OUT/$tree/outputs/$deck"
        : >"$OUT/$tree/outputs/$deck/cli-failed-$tree-exit-$code"
    done
}

# Adds the number of decks that ran in both trees to the outputs row of the report.
cite_cli_decks() {
    local report="$REPORT/differential-report.md" count
    count=$(($(comm -12 <(LC_ALL=C sort "$OUT/cli-decks-base.txt") <(LC_ALL=C sort "$OUT/cli-decks-head.txt") | wc -l)))
    [[ -f "$report" ]] || refuse "the comparator wrote no $report"
    sed -i -E "s/^\| outputs \| ([0-9]+) files \|\$/| outputs | \1 files from $count CLI decks |/" "$report"
    grep -Fq "files from $count CLI decks |" "$report" \
        || refuse "$report has no outputs row to cite the CLI decks in"
    echo "CLI decks compared: $count"
}

trap 'on_signal SIGHUP 129' HUP
trap 'on_signal SIGINT 130' INT
trap 'on_signal SIGTERM 143' TERM
trap on_exit EXIT

begin_phase prepare
for tree in "${TREES[@]}"; do
    remove_worktree "${WT[$tree]}"
done
rm -rf "${OUT:?}/base" "$OUT/head" "$REPORT" "$OUT/case"
mkdir -p "$OUT/worktrees" "$REPORT"
end_phase

begin_phase worktrees
for tree in "${TREES[@]}"; do
    created+=("${WT[$tree]}")
    git -C "$ROOT" worktree add --detach "${WT[$tree]}" "${SHA[$tree]}"
done
end_phase

begin_phase overlay base
overlay_base
end_phase

for tree in "${TREES[@]}"; do
    begin_phase toolchain "$tree"
    record_toolchain "$tree"
    end_phase
    begin_phase submodules "$tree"
    init_submodules "${WT[$tree]}"
    end_phase
done

if [[ "$synthetic" == yes ]]; then
    begin_phase synthetic-fact-change head
    raise_synthetic_thermal_cost
    end_phase
fi

for tree in "${TREES[@]}"; do
    run_emitter "$tree" highs "${HIGHS_FEATURES[@]}"
    run_emitter "$tree" clp "${CLP_FEATURES[@]}"
    run_cli "$tree"
done
if [[ "$all_decks" == yes ]]; then
    settle_cli_failures
fi

begin_phase compare
status=0
"$PY" "${WT[head]}/scripts/ci/differential_compare.py" \
    --base "$OUT/base" --head "$OUT/head" --out "$REPORT" "${REMAP_ARGS[@]}" || status=$?
if [[ "$status" -le 1 ]]; then
    cite_cli_decks
fi
compare_status="$status"
end_phase
exit "$compare_status"
