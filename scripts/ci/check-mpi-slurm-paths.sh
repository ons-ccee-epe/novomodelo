#!/usr/bin/env bash
#
# check-mpi-slurm-paths.sh — the paths filter of the MPI SLURM workflow covers
# what the binary it tests is built from.
#
# The workflow builds novomodelo-cli and runs it under SLURM. A change to any
# crate that binary is built from can break the MPI run, so the filter must hold
# "crates/<crate>/**" for every workspace crate in the binary's dependency
# closure, and the root build inputs (Cargo.toml, Cargo.lock,
# rust-toolchain.toml). The closure is read from cargo metadata --no-deps:
# novomodelo-cli and every workspace crate reached through a path dependency of
# kind normal or build, optional ones included (the MPI build enables them).
#
# Defects, one line each:
#   * the workflow does not build "-p novomodelo-cli" (the closure would not be
#     the one the job tests);
#   * the pull_request and push paths lists differ;
#   * a closure crate or a root build input is missing from a list;
#   * an entry under a closure crate other than its "/**" glob (it adds
#     nothing);
#   * an entry whose path before the first "*" does not exist.
#
# Usage: check-mpi-slurm-paths.sh [--verify] [--workflow FILE] [--root DIR]
#   --root      the workspace to read; default: the repository root.
#   --workflow  default: <root>/.github/workflows/mpi-slurm.yml.
#   --verify    writes a fixture workspace and workflows under $TMPDIR and fails
#               unless exactly their expected defects are reported. The fixture
#               is always removed.
#
# Exit codes: 0 pass (or --verify succeeded); 1 defects (or --verify
# misreported); 2 script error.

set -euo pipefail
shopt -s inherit_errexit

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
readonly REPO_ROOT
readonly BIN_PACKAGE="novomodelo-cli"
readonly ROOT_INPUTS=("Cargo.toml" "Cargo.lock" "rust-toolchain.toml")

CLEANUP=()
cleanup() {
    [[ ${#CLEANUP[@]} -eq 0 ]] || rm -rf -- "${CLEANUP[@]}"
}
trap cleanup EXIT

die() {
    echo "check-mpi-slurm-paths: $*" >&2
    exit 2
}

# Prints the root-relative directory of every crate in the closure.
closure_dirs() {
    local root="$1"
    (cd "$REPO_ROOT" && cargo metadata --no-deps --format-version 1 \
        --manifest-path "$root/Cargo.toml") |
        jq -r --arg root "$root/" --arg bin "$BIN_PACKAGE" '
            (.packages | map({key: .name, value: {
                dir: (.manifest_path | ltrimstr($root) | rtrimstr("/Cargo.toml")),
                deps: [.dependencies[]
                       | select(.path != null and (.kind == null or .kind == "build"))
                       | .name]}}) | from_entries) as $p
            | if $p[$bin] == null then error("no package \($bin)") else . end
            | def grow: (. + [.[] | $p[.].deps[]]) | unique;
              [$bin] | until(grow == .; grow) | .[] | $p[.].dir'
}

# Prints "event<TAB>entry" for every entry of the paths list of each event
# under "on:".
filter_entries() {
    awk '
        /^on:/ { in_on = 1; next }
        in_on && /^[^ #]/ { in_on = 0 }
        !in_on { next }
        /^  [a-z_]+:/ { event = $1; sub(/:$/, "", event); in_paths = 0; next }
        /^    paths:/ { in_paths = 1; next }
        in_paths && /^      - / {
            entry = $0
            sub(/^      - /, "", entry)
            gsub(/^"|"$/, "", entry)
            print event "\t" entry
            next
        }
        /^    [^ ]/ { in_paths = 0 }
    ' "$1"
}

# Prints one defect line per finding for WORKFLOW against ROOT.
report() {
    local root="$1" workflow="$2" name="$3"
    local entries pr push dir input entry prefix
    entries="$(filter_entries "$workflow")"
    pr="$(awk -F'\t' '$1 == "pull_request" { print $2 }' <<<"$entries")"
    push="$(awk -F'\t' '$1 == "push" { print $2 }' <<<"$entries")"

    grep -Eq -- "-p ${BIN_PACKAGE}( |$)" "$workflow" ||
        echo "$name: does not build -p $BIN_PACKAGE"
    [[ "$pr" == "$push" ]] ||
        echo "$name: the pull_request and push paths lists differ"

    local closure
    closure="$(closure_dirs "$root")"
    local event list
    for event in pull_request push; do
        if [[ "$event" == pull_request ]]; then list="$pr"; else list="$push"; fi
        while IFS= read -r dir; do
            grep -Fxq -- "$dir/**" <<<"$list" ||
                echo "$name: $event paths lack \"$dir/**\""
        done <<<"$closure"
        for input in "${ROOT_INPUTS[@]}"; do
            grep -Fxq -- "$input" <<<"$list" ||
                echo "$name: $event paths lack \"$input\""
        done
        while IFS= read -r entry; do
            [[ -n "$entry" ]] || continue
            while IFS= read -r dir; do
                if [[ "$entry" == "$dir/"* && "$entry" != "$dir/**" ]]; then
                    echo "$name: $event entry \"$entry\" is inside \"$dir/**\""
                fi
            done <<<"$closure"
            prefix="${entry%%\**}"
            prefix="${prefix%/}"
            [[ -e "$root/$prefix" ]] ||
                echo "$name: $event entry \"$entry\" names no path"
        done <<<"$list"
    done
}

check() {
    local root="$1" workflow="$2"
    [[ -f "$workflow" ]] || die "workflow not found: $workflow"
    local defects
    defects="$(report "$root" "$workflow" "${workflow#"$root"/}")"
    if [[ -n "$defects" ]]; then
        echo "$defects"
        echo "FAIL: $(wc -l <<<"$defects") paths-filter defect(s)"
        return 1
    fi
    echo "OK: the paths filter covers the dependency closure of $BIN_PACKAGE"
}

write_crate() {
    local dir="$1" name="$2" deps="$3"
    mkdir -p "$dir/src"
    printf '[package]\nname = "%s"\nversion = "0.0.0"\nedition = "2021"\n%s' \
        "$name" "$deps" >"$dir/Cargo.toml"
    : >"$dir/src/lib.rs"
}

fixture_workflow() {
    local out="$1" build="$2" pr_drop="$3" push_extra="$4" e
    {
        printf 'name: fx\n\non:\n  workflow_dispatch:\n  pull_request:\n    branches: [main]\n    paths:\n'
        for e in "${FIXTURE_ENTRIES[@]}"; do
            [[ "$e" == "$pr_drop" ]] || printf '      - "%s"\n' "$e"
        done
        printf '  push:\n    branches: [main]\n    tags:\n      - "v*"\n    paths:\n'
        for e in "${FIXTURE_ENTRIES[@]}"; do printf '      - "%s"\n' "$e"; done
        [[ -z "$push_extra" ]] || printf '%s' "$push_extra"
        printf '\njobs:\n  j:\n    runs-on: ubuntu-24.04\n    steps:\n      - run: %s\n' "$build"
    } >"$out"
}

readonly FIXTURE_ENTRIES=(
    "crates/lib-a/**" "crates/lib-b/**" "crates/lib-build/**" "crates/lib-opt/**"
    "crates/novomodelo-cli/**" "Cargo.toml" "Cargo.lock" "rust-toolchain.toml"
    "examples/x/**" ".github/workflows/fx.yml"
)

verify() {
    local fx
    fx="$(mktemp -d)"
    CLEANUP+=("$fx")
    fx="$(cd "$fx" && pwd -P)"
    printf '[workspace]\nmembers = ["crates/*"]\nresolver = "2"\n' >"$fx/Cargo.toml"
    : >"$fx/Cargo.lock"
    : >"$fx/rust-toolchain.toml"
    mkdir -p "$fx/examples/x" "$fx/.github/workflows"
    write_crate "$fx/crates/novomodelo-cli" novomodelo-cli \
        $'[dependencies]\nlib-a = { path = "../lib-a" }\nlib-opt = { path = "../lib-opt", optional = true }\n[build-dependencies]\nlib-build = { path = "../lib-build" }\n[dev-dependencies]\nlib-dev = { path = "../lib-dev" }\n'
    write_crate "$fx/crates/lib-a" lib-a $'[dependencies]\nlib-b = { path = "../lib-b" }\n'
    local leaf
    for leaf in lib-b lib-opt lib-build lib-dev other; do
        write_crate "$fx/crates/$leaf" "$leaf" ""
    done

    local wf="$fx/.github/workflows/fx.yml" got expected status=0
    fixture_workflow "$wf" "cargo build --release --features mpi -p novomodelo-cli" "" ""
    got="$(report "$fx" "$wf" fx.yml)"
    if [[ -n "$got" ]]; then
        echo "verify: the complete filter reported:"
        echo "$got"
        status=1
    fi

    fixture_workflow "$wf" "cargo build --release -p other" "crates/lib-b/**" \
        $'      - "crates/lib-a/src/**"\n      - "examples/gone/**"\n      - "crates/lib-dev/**"\n'
    got="$(report "$fx" "$wf" fx.yml)"
    expected='fx.yml: does not build -p novomodelo-cli
fx.yml: the pull_request and push paths lists differ
fx.yml: pull_request paths lack "crates/lib-b/**"
fx.yml: push entry "crates/lib-a/src/**" is inside "crates/lib-a/**"
fx.yml: push entry "examples/gone/**" names no path'
    if [[ "$got" != "$expected" ]]; then
        echo "verify: expected:"
        echo "$expected"
        echo "verify: got:"
        echo "$got"
        status=1
    fi
    [[ $status -ne 0 ]] || echo "OK: --verify reported exactly the fixture defects"
    return "$status"
}

mode=check
root="$REPO_ROOT"
workflow=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --verify) mode=verify; shift ;;
        --root)
            [[ $# -ge 2 ]] || die "--root needs a value"
            root="$(cd "$2" && pwd -P)" || die "--root: no such directory: $2"
            shift 2
            ;;
        --workflow)
            [[ $# -ge 2 ]] || die "--workflow needs a value"
            workflow="$2"
            shift 2
            ;;
        *) die "unknown argument: $1" ;;
    esac
done
command -v jq >/dev/null || die "jq not found"
command -v cargo >/dev/null || die "cargo not found"
if [[ "$mode" == verify ]]; then
    verify
else
    check "$root" "${workflow:-$root/.github/workflows/mpi-slurm.yml}"
fi
