#!/usr/bin/env python3
"""Compare the differential trees of two commits: template facts, parity hashes and
CLI outputs.

    differential_compare.py --base DIR --head DIR [--out DIR]
    differential_compare.py --verify

Exits 0 when the trees match, 1 when they differ or a layer compared nothing, and 2
on a usage or environment error. The report goes to stdout and, with --out, to
<out>/differential-report.md.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path, PurePosixPath
from typing import NoReturn, TypeVar

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[2] / "crates" / "novomodelo-python" / "tests"),
)

try:
    import pyarrow as pa
    import pyarrow.parquet as pq
    from _output_compare import (
        CLOCK_JSON_POINTERS,
        CLOCK_PARQUET_COLUMNS,
        drop_masked,
        json_mismatches,
        parquet_mismatches,
        relative_files,
    )
except ImportError as err:
    print(
        f"differential_compare: cannot import {err.name}: {err}",
        file=sys.stderr,
    )
    raise SystemExit(2) from err

FACTS_FORMAT_LINE = "novomodelo-template-facts 1"
KEY_SEPARATOR_IN_FILE_NAME = "__"
REPORT_NAME = "differential-report.md"
SIDES = ("base", "head")
BUILD_IDENTITY_KEYS = ("software_version", "solver_version")

FIXTURE_EXIT_CODES: dict[str, int] = {
    "identical": 0,
    "fact_change": 1,
    "parity_change": 1,
    "unmasked_value": 1,
    "masked_fields": 0,
    "signed_zero": 1,
    "empty": 1,
}

_Loaded = TypeVar("_Loaded")


def _fail(message: str) -> NoReturn:
    print(f"differential_compare: {message}", file=sys.stderr)
    raise SystemExit(2)


def _is_sha256_hex(text: str) -> bool:
    return len(text) == 64 and all(c in "0123456789abcdef" for c in text)


def _read_facts(path: Path) -> dict[str, tuple[int, str]]:
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as err:
        _fail(f"cannot read {path}: {err}")
    if not lines or lines[0] != FACTS_FORMAT_LINE:
        _fail(f"{path}: the first line is not {FACTS_FORMAT_LINE!r}")
    groups: dict[str, tuple[int, str]] = {}
    for number, line in enumerate(lines[1:], start=2):
        fields = line.split("\t")
        if len(fields) != 3 or not fields[1].isdigit() or not _is_sha256_hex(fields[2]):
            _fail(f"{path}:{number}: not <group>\\t<n_bytes>\\t<sha256>: {line!r}")
        group, n_bytes, digest = fields
        if group in groups:
            _fail(f"{path}:{number}: group {group} appears twice")
        groups[group] = (int(n_bytes), digest)
    return groups


def _facts_by_deck(facts_dir: Path) -> dict[str, dict[str, tuple[int, str]]]:
    return {
        path.stem.replace(KEY_SEPARATOR_IN_FILE_NAME, "/"): _read_facts(path)
        for path in sorted(facts_dir.glob("*.txt"))
    }


def _fact_detail(fact: tuple[int, str] | None) -> str:
    return "absent" if fact is None else f"{fact[0]} bytes {fact[1]}"


def _compare_facts(base: Path, head: Path) -> tuple[str, list[str]]:
    missing = [
        side
        for side, tree in zip(SIDES, (base, head), strict=True)
        if not (tree / "facts").is_dir()
    ]
    if missing:
        return "0 groups in 0 decks", [
            f"facts: no facts/ directory in {side}" for side in missing
        ]
    base_decks = _facts_by_deck(base / "facts")
    head_decks = _facts_by_deck(head / "facts")
    findings: list[str] = []
    compared_groups = 0
    compared_decks = 0
    for key in sorted(base_decks.keys() | head_decks.keys()):
        if key not in head_decks:
            findings.append(f"facts: {key} only in base")
            continue
        if key not in base_decks:
            findings.append(f"facts: {key} only in head")
            continue
        compared_decks += 1
        base_groups, head_groups = base_decks[key], head_decks[key]
        for group in sorted(base_groups.keys() | head_groups.keys()):
            base_fact, head_fact = base_groups.get(group), head_groups.get(group)
            if base_fact is not None and head_fact is not None:
                compared_groups += 1
            if base_fact != head_fact:
                findings.append(f"facts: {key} {group}")
                findings.append(f"    base: {_fact_detail(base_fact)}")
                findings.append(f"    head: {_fact_detail(head_fact)}")
    if compared_groups == 0:
        findings.append("facts: no group compared")
    return f"{compared_groups} groups in {compared_decks} decks", findings


def _paired_files(
    base_dir: Path, head_dir: Path
) -> tuple[list[str], list[tuple[str, str]]]:
    base_files = relative_files(base_dir) if base_dir.is_dir() else set()
    head_files = relative_files(head_dir) if head_dir.is_dir() else set()
    one_sided = [
        (rel, "base" if rel in base_files else "head")
        for rel in sorted(base_files ^ head_files)
    ]
    return sorted(base_files & head_files), one_sided


def _compare_parity(base: Path, head: Path) -> tuple[str, list[str]] | None:
    base_dir, head_dir = base / "parity", head / "parity"
    if not base_dir.is_dir() and not head_dir.is_dir():
        return None
    shared, one_sided = _paired_files(base_dir, head_dir)
    findings = [
        f"parity: {rel.removesuffix('.sha256')} only in {side}"
        for rel, side in one_sided
    ]
    for rel in shared:
        base_bytes = (base_dir / rel).read_bytes()
        head_bytes = (head_dir / rel).read_bytes()
        if base_bytes != head_bytes:
            findings.append(f"parity: {rel.removesuffix('.sha256')}")
            for side, data in zip(SIDES, (base_bytes, head_bytes), strict=True):
                findings.append(f"    {side}: {data.decode(errors='replace').strip()}")
    if not shared:
        findings.append("parity: no file compared")
    return f"{len(shared)} files", findings


def _load_pair(
    rel: str,
    paths: tuple[Path, Path],
    load: Callable[[Path], _Loaded],
    errors: tuple[type[Exception], ...],
) -> tuple[list[_Loaded], list[str]]:
    loaded: list[_Loaded] = []
    unreadable: list[str] = []
    for side, path in zip(SIDES, paths, strict=True):
        try:
            loaded.append(load(path))
        except errors as err:
            unreadable.append(f"outputs: {rel} unreadable in {side}: {err}")
    return loaded, unreadable


def _json_masks(rel: str) -> tuple[str, ...]:
    masks = [
        pointer
        for name, pointers in CLOCK_JSON_POINTERS.items()
        if rel.endswith("/" + name)
        for pointer in pointers
    ]
    if PurePosixPath(rel).name == "metadata.json":
        masks.extend(BUILD_IDENTITY_KEYS)
    return tuple(masks)


def _load_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _compare_json(rel: str, paths: tuple[Path, Path]) -> list[str]:
    docs, unreadable = _load_pair(rel, paths, _load_json, (OSError, ValueError))
    if unreadable:
        return unreadable
    masks = _json_masks(rel)
    base_doc, head_doc = (drop_masked(doc, masks) for doc in docs)
    return [
        f"outputs: {line}"
        for line in json_mismatches(base_doc, head_doc, rel, sides=SIDES)
    ]


def _load_parquet(path: Path) -> pa.Table:
    return pq.ParquetFile(path).read().replace_schema_metadata()


def _compare_parquet(rel: str, paths: tuple[Path, Path]) -> list[str]:
    tables, unreadable = _load_pair(
        rel, paths, _load_parquet, (OSError, ValueError, pa.ArrowException)
    )
    if unreadable:
        return unreadable
    base_table, head_table = tables
    return [
        f"outputs: {rel} {line}"
        for line in parquet_mismatches(
            base_table,
            head_table,
            CLOCK_PARQUET_COLUMNS,
            sides=SIDES,
            float_bits=True,
        )
    ]


def _compare_bytes(rel: str, paths: tuple[Path, Path]) -> list[str]:
    if filecmp.cmp(*paths, shallow=False):
        return []
    return [f"outputs: {rel} bytes differ"]


def _is_policy_manifest(rel: str) -> bool:
    path = PurePosixPath(rel)
    return path.name == "manifest.bin" and path.parent.name == "policy"


def _compare_outputs(base: Path, head: Path) -> tuple[str, list[str]] | None:
    base_dir, head_dir = base / "outputs", head / "outputs"
    if not base_dir.is_dir() and not head_dir.is_dir():
        return None
    shared, one_sided = _paired_files(base_dir, head_dir)
    findings = [f"outputs: {rel} only in {side}" for rel, side in one_sided]
    compared = 0
    for rel in shared:
        if _is_policy_manifest(rel):
            continue
        compared += 1
        paths = (base_dir / rel, head_dir / rel)
        suffix = PurePosixPath(rel).suffix
        if suffix == ".json":
            findings.extend(_compare_json(rel, paths))
        elif suffix == ".parquet":
            findings.extend(_compare_parquet(rel, paths))
        else:
            findings.extend(_compare_bytes(rel, paths))
    if compared == 0:
        findings.append("outputs: no file compared")
    return f"{compared} files", findings


def compare_trees(base: Path, head: Path) -> tuple[int, str]:
    """Return the exit code and the Markdown report of comparing two trees."""
    for side, tree in zip(SIDES, (base, head), strict=True):
        if not tree.is_dir():
            _fail(f"the {side} tree {tree} is not a directory")
    layers = {
        "facts": _compare_facts(base, head),
        "parity": _compare_parity(base, head),
        "outputs": _compare_outputs(base, head),
    }
    findings = [line for layer in layers.values() if layer for line in layer[1]]
    code = 1 if findings else 0
    rows = [
        f"| {name} | {layer[0] if layer else 'absent'} |"
        for name, layer in layers.items()
    ]
    verdict = (
        "The trees differ, or a layer compared nothing." if code else "No difference."
    )
    body = "\n".join(findings) if findings else "(none)"
    report = "\n".join(
        [
            "# Differential comparison",
            "",
            f"- base: `{base}`",
            f"- head: `{head}`",
            "",
            "| layer | compared |",
            "| --- | --- |",
            *rows,
            "",
            "## Findings",
            "",
            "```text",
            body,
            "```",
            "",
            f"{verdict} Exit code {code}.",
            "",
        ]
    )
    return code, report


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


_FIXTURE_DECKS = ("examples/1dtoy", "examples/4ree")
_FIXTURE_LP_GROUPS = (
    "lp.col_bounds",
    "lp.dims",
    "lp.objective",
    "lp.row_bounds",
    "lp.scaling",
    "lp.sparsity",
    "lp.values",
)
_FIXTURE_GOLDEN_CASES = ("D06", "D15")


def _write_json(path: Path, doc: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")


def _write_parquet(path: Path, table: pa.Table, writer: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(table.replace_schema_metadata({"writer": writer}), path)


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _write_fixture_facts(facts_dir: Path, edit: str | None) -> None:
    facts_dir.mkdir(parents=True)
    for key in _FIXTURE_DECKS:
        lines = [FACTS_FORMAT_LINE]
        for group in _FIXTURE_LP_GROUPS:
            seed = f"{key} {group}"
            if edit == "fact_change" and (key, group) == (
                "examples/1dtoy",
                "lp.objective",
            ):
                seed += " changed"
            lines.append(f"{group}\t{8 * len(group)}\t{_digest(seed)}")
        name = key.replace("/", KEY_SEPARATOR_IN_FILE_NAME) + ".txt"
        (facts_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_fixture_parity(parity_dir: Path, edit: str | None) -> None:
    parity_dir.mkdir(parents=True)
    for label in _FIXTURE_GOLDEN_CASES:
        seed = label + (
            " changed" if edit == "parity_change" and label == "D06" else ""
        )
        (parity_dir / f"{label}.sha256").write_text(
            _digest(seed) + "\n", encoding="utf-8"
        )


def _write_fixture_outputs(deck: Path, edit: str | None) -> None:
    masked = edit == "masked_fields"
    _write_json(
        deck / "training" / "metadata.json",
        {
            "software": "novomodelo",
            "software_version": "0.2.0" if masked else "0.1.0",
            "solver": "highs",
            "solver_version": "1.14.0" if masked else "1.13.1",
            "started_at": "2026-01-02T00:00:00Z" if masked else "2026-01-01T00:00:00Z",
            "completed_at": "2026-01-01T00:00:01Z",
            "duration_seconds": 1.0,
            "status": "complete",
            "iterations": {"completed": 4, "converged_at": None},
            "solve_stats": {
                "total_lp_solves": 41 if edit == "unmasked_value" else 40,
                "forward_solve_seconds": 0.25,
                "backward_solve_seconds": 0.5,
            },
            "setup": {"load_seconds": 0.75 if masked else 0.5},
        },
    )
    _write_json(
        deck / "simulation" / "metadata.json",
        {
            "software": "novomodelo",
            "software_version": "0.2.0" if masked else "0.1.0",
            "solver": "highs",
            "solver_version": "1.14.0" if masked else "1.13.1",
            "started_at": "2026-01-01T00:00:02Z",
            "completed_at": "2026-01-01T00:00:03Z",
            "duration_seconds": 1.0,
            "scenarios": {"total": 2, "completed": 2, "failed": 0},
            "solve_stats": {"total_lp_solves": 8, "solve_seconds": 0.125},
        },
    )
    _write_json(
        deck / "training" / "dictionaries" / "codes.json",
        {
            "entity_type": {"0": "hydro", "1": "thermal"},
            "generated_at": (
                "2026-01-02T00:00:00+00:00" if masked else "2026-01-01T00:00:00+00:00"
            ),
        },
    )
    writer = "head" if masked else "base"
    _write_parquet(
        deck / "training" / "convergence.parquet",
        pa.table(
            {
                "iteration": pa.array([1, 2], pa.int32()),
                "lower_bound": pa.array(
                    [-0.0 if edit == "signed_zero" else 0.0, 812.5], pa.float64()
                ),
            }
        ),
        writer,
    )
    _write_parquet(
        deck / "training" / "solver" / "iterations.parquet",
        pa.table(
            {
                "iteration": pa.array([1, 2], pa.int32()),
                "simplex_iterations": pa.array([12, 9], pa.uint64()),
                "solve_time_ms": pa.array(
                    [3.5, 4.25] if masked else [1.5, 2.25], pa.float64()
                ),
            }
        ),
        writer,
    )
    _write_bytes(
        deck / "policy" / "manifest.bin", b"created_at " + writer.encode() + b"\n"
    )
    _write_bytes(deck / "policy" / "cuts" / "000.bin", bytes(range(16)))
    _write_bytes(deck / "training" / "_SUCCESS", b"")


def _write_fixture_tree(tree: Path, case: str, *, head: bool) -> None:
    edit = case if head else None
    _write_fixture_facts(tree / "facts", edit)
    _write_fixture_parity(tree / "parity" / "highs", edit)
    outputs = tree / "outputs"
    outputs.mkdir()
    if case != "empty":
        _write_fixture_outputs(outputs / _FIXTURE_DECKS[0], edit)


def build_fixture_pair(root: Path, case: str) -> tuple[Path, Path]:
    """Write the base and head trees of fixture `case` under `root`."""
    if case not in FIXTURE_EXIT_CODES:
        raise ValueError(f"unknown fixture case {case!r}")
    base, head = root / "base", root / "head"
    _write_fixture_tree(base, case, head=False)
    _write_fixture_tree(head, case, head=True)
    return base, head


def _verify() -> int:
    failed = False
    with tempfile.TemporaryDirectory(prefix="differential-verify-") as scratch:
        for case, expected in FIXTURE_EXIT_CODES.items():
            code, report = compare_trees(
                *build_fixture_pair(Path(scratch) / case, case)
            )
            if code == expected:
                print(f"ok {case} (exit {code})")
            else:
                failed = True
                print(f"FAIL {case} (exit {code}, expected {expected})")
                print(report, end="")
    return 1 if failed else 0


def _compare_and_report(base: Path, head: Path, out: Path | None) -> int:
    code, report = compare_trees(base, head)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        (out / REPORT_NAME).write_text(report, encoding="utf-8")
    print(report, end="")
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Compare the differential trees of two commits."
    )
    parser.add_argument("--base", type=Path, help="the tree of the base commit")
    parser.add_argument("--head", type=Path, help="the tree of the head commit")
    parser.add_argument("--out", type=Path, help=f"write {REPORT_NAME} here")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare every built-in fixture pair and check its exit code",
    )
    args = parser.parse_args(argv)
    tree_options = (args.base, args.head, args.out)
    if args.verify and any(option is not None for option in tree_options):
        parser.error("--verify takes no other option")
    if not args.verify and (args.base is None or args.head is None):
        parser.error("--base and --head are required unless --verify is given")
    try:
        if args.verify:
            return _verify()
        return _compare_and_report(args.base, args.head, args.out)
    except OSError as err:
        _fail(f"I/O error: {err}")


if __name__ == "__main__":
    sys.exit(main())
