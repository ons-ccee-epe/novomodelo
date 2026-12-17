#!/usr/bin/env python3
"""Compare the differential trees of two commits: template facts, parity hashes and
CLI outputs.

    differential_compare.py --base DIR --head DIR [--out DIR] [--remap FILE]
    differential_compare.py --list-overlays [--remap FILE]
    differential_compare.py --verify

The remap declaration is differential-remap.txt next to this script, or FILE; its
rename-group entries rename groups in the base facts before the facts are compared,
its add entries declare items present only in the head, its change entries declare an
expected change in an output file present in both trees, and --list-overlays prints
its overlay paths, one per line.

Exits 0 when the trees match, 1 when they differ or a layer compared nothing, and 2
on a usage or environment error or an invalid remap declaration. The report goes to
stdout and, with --out, to <out>/differential-report.md.
"""

from __future__ import annotations

import argparse
import filecmp
import hashlib
import json
import sys
import tempfile
from collections.abc import Callable, Sequence
from fnmatch import fnmatchcase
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
REMAP_FILE = Path(__file__).resolve().with_name("differential-remap.txt")
RENAME_GROUP = "rename-group"
OVERLAY = "overlay"
ADD = "add"
ADD_LAYERS = ("facts", "parity", "outputs")
CHANGE = "change"
CHANGE_LAYER = "outputs"
RENAME_HINT = (
    " (declare a rename with rename-group in scripts/ci/differential-remap.txt)"
)

# One remap declaration line: its `<file>:<line>` location, its type, its operands.
RemapEntry = tuple[str, str, tuple[str, ...]]

FIXTURE_EXIT_CODES: dict[str, int] = {
    "identical": 0,
    "fact_change": 1,
    "parity_change": 1,
    "unmasked_value": 1,
    "masked_fields": 0,
    "signed_zero": 1,
    "empty": 1,
    "declared_rename": 0,
    "undeclared_rename": 1,
    "declared_addition": 0,
    "undeclared_addition": 1,
    "declared_change": 0,
    "undeclared_change": 1,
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


def _remap_operands(where: str, kind: str, rest: str) -> tuple[str, ...]:
    if kind == RENAME_GROUP:
        groups = tuple(rest.split())
        if len(groups) != 2:
            _fail(f"{where}: not 'rename-group <group in base> <group in head>'")
        if groups[0] == groups[1]:
            _fail(f"{where}: rename-group renames {groups[0]} onto itself")
        return groups
    if kind == OVERLAY:
        if not rest:
            _fail(f"{where}: not 'overlay <path relative to the repository root>'")
        overlay = PurePosixPath(rest)
        if overlay.is_absolute() or ".." in overlay.parts:
            _fail(f"{where}: the overlay {rest} is not under the repository root")
        return (str(overlay),)
    if kind == ADD:
        parts = rest.split(maxsplit=1)
        if len(parts) != 2:
            _fail(f"{where}: not 'add <{'|'.join(ADD_LAYERS)}> <pattern>'")
        if parts[0] not in ADD_LAYERS:
            _fail(
                f"{where}: unknown add layer {parts[0]!r}, not {', '.join(ADD_LAYERS)}"
            )
        return (parts[0], parts[1])
    if kind == CHANGE:
        parts = rest.split(maxsplit=1)
        if len(parts) != 2:
            _fail(
                f"{where}: not 'change {CHANGE_LAYER} "
                "<path relative to a deck's outputs directory>'"
            )
        if parts[0] != CHANGE_LAYER:
            _fail(f"{where}: unknown change layer {parts[0]!r}, not {CHANGE_LAYER}")
        if any(wildcard in parts[1] for wildcard in "*?["):
            _fail(f"{where}: the change path {parts[1]} has a wildcard")
        changed = PurePosixPath(parts[1])
        if changed.is_absolute() or ".." in changed.parts:
            _fail(
                f"{where}: the change path {parts[1]} is not under a deck's "
                "outputs directory"
            )
        return (parts[0], str(changed))
    _fail(
        f"{where}: unknown line type {kind!r}, not rename-group, overlay, add or change"
    )


def read_remap(path: Path, *, required: bool) -> list[RemapEntry]:
    """Read and validate the remap declaration at `path`. An absent file declares
    nothing, unless `required`."""
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        if required:
            _fail(f"the remap file {path} does not exist")
        return []
    except (OSError, UnicodeDecodeError) as err:
        _fail(f"cannot read {path}: {err}")
    entries: list[RemapEntry] = []
    declared_at: dict[tuple[str, ...], int] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        where = f"{path}:{number}"
        fields = line.split(maxsplit=1)
        kind = fields[0]
        operands = _remap_operands(where, kind, fields[1] if len(fields) == 2 else "")
        identity = (kind, *operands) if kind in (ADD, CHANGE) else (kind, operands[0])
        first = declared_at.setdefault(identity, number)
        if first != number:
            if kind == RENAME_GROUP:
                repeated = f"{operands[0]} is already renamed"
            elif kind in (ADD, CHANGE):
                repeated = f"{kind} {operands[0]} {operands[1]} is already declared"
            else:
                repeated = f"the overlay {operands[0]} is already declared"
            _fail(f"{where}: {repeated} on line {first}")
        entries.append((where, kind, operands))
    return entries


def _rename_base_groups(
    decks: dict[str, dict[str, tuple[int, str]]],
    renames: Sequence[tuple[str, str, str]],
) -> set[str]:
    applied: set[str] = set()
    for where, source, target in renames:
        for key in sorted(decks):
            groups = decks[key]
            if source not in groups:
                continue
            if target in groups:
                _fail(
                    f"{where}: rename-group {source} {target}: "
                    f"the base deck {key} already has {target}"
                )
            groups[target] = groups.pop(source)
            applied.add(where)
    return applied


class _Additions:
    """The `add` entries of one comparison and the head-only items they declared."""

    def __init__(self, remap: Sequence[RemapEntry]) -> None:
        self._entries = [
            (where, operands[0], operands[1])
            for where, kind, operands in remap
            if kind == ADD
        ]
        self.declared: list[str] = []
        self.used: set[str] = set()

    def declare(self, layer: str, key: str, side: str, line: str) -> bool:
        """Whether an `add` of `layer` covers `key`, an item only in `side`; only an
        item only in the head can be covered, and `line` is then reported as a
        declared addition."""
        if side != "head":
            return False
        covering = [
            where
            for where, entry_layer, pattern in self._entries
            if entry_layer == layer and fnmatchcase(key, pattern)
        ]
        if covering:
            self.used.update(covering)
            self.declared.append(line)
        return bool(covering)


class _Changes:
    """The `change` entries of one comparison and the findings of the shared output
    files they declared."""

    def __init__(self, remap: Sequence[RemapEntry]) -> None:
        self._entries = [
            (where, operands[1]) for where, kind, operands in remap if kind == CHANGE
        ]
        self.declared: list[str] = []
        self.used: set[str] = set()

    def declare(self, rel: str, found: list[str]) -> bool:
        """Whether a `change` covers the shared output file `rel`, whose comparison
        gave the findings `found`; they are then reported as declared changes."""
        covering = [where for where, path in self._entries if rel.endswith("/" + path)]
        if covering:
            self.used.update(covering)
            self.declared.extend(found)
        return bool(covering)


def _facts_by_deck(facts_dir: Path) -> dict[str, dict[str, tuple[int, str]]]:
    return {
        path.stem.replace(KEY_SEPARATOR_IN_FILE_NAME, "/"): _read_facts(path)
        for path in sorted(facts_dir.glob("*.txt"))
    }


def _fact_detail(fact: tuple[int, str] | None) -> str:
    return "absent" if fact is None else f"{fact[0]} bytes {fact[1]}"


def _compare_facts(
    base: Path,
    head: Path,
    renames: Sequence[tuple[str, str, str]],
    additions: _Additions,
) -> tuple[str, list[str], set[str]]:
    missing = [
        side
        for side, tree in zip(SIDES, (base, head), strict=True)
        if not (tree / "facts").is_dir()
    ]
    if missing:
        return (
            "0 groups in 0 decks",
            [f"facts: no facts/ directory in {side}" for side in missing],
            set(),
        )
    base_decks = _facts_by_deck(base / "facts")
    head_decks = _facts_by_deck(head / "facts")
    applied = _rename_base_groups(base_decks, renames)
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
                one_sided = base_fact is None or head_fact is None
                side = "head" if base_fact is None else "base"
                declared = f"facts: {key} {group} only in head"
                if one_sided and additions.declare("facts", group, side, declared):
                    continue
                findings.append(
                    f"facts: {key} {group}{RENAME_HINT if one_sided else ''}"
                )
                findings.append(f"    base: {_fact_detail(base_fact)}")
                findings.append(f"    head: {_fact_detail(head_fact)}")
    if compared_groups == 0:
        findings.append("facts: no group compared")
    return f"{compared_groups} groups in {compared_decks} decks", findings, applied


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


def _compare_parity(
    base: Path, head: Path, additions: _Additions
) -> tuple[str, list[str]] | None:
    base_dir, head_dir = base / "parity", head / "parity"
    if not base_dir.is_dir() and not head_dir.is_dir():
        return None
    shared, one_sided = _paired_files(base_dir, head_dir)
    findings: list[str] = []
    for rel, side in one_sided:
        label = rel.removesuffix(".sha256")
        line = f"parity: {label} only in {side}"
        if not additions.declare("parity", label, side, line):
            findings.append(line)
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


def _compare_outputs(
    base: Path, head: Path, additions: _Additions, changes: _Changes
) -> tuple[str, list[str]] | None:
    base_dir, head_dir = base / "outputs", head / "outputs"
    if not base_dir.is_dir() and not head_dir.is_dir():
        return None
    shared, one_sided = _paired_files(base_dir, head_dir)
    findings: list[str] = []
    for rel, side in one_sided:
        line = f"outputs: {rel} only in {side}"
        if not additions.declare("outputs", rel, side, line):
            findings.append(line)
    compared = 0
    for rel in shared:
        if _is_policy_manifest(rel):
            continue
        compared += 1
        paths = (base_dir / rel, head_dir / rel)
        suffix = PurePosixPath(rel).suffix
        if suffix == ".json":
            found = _compare_json(rel, paths)
        elif suffix == ".parquet":
            found = _compare_parquet(rel, paths)
        else:
            found = _compare_bytes(rel, paths)
        if not (found and changes.declare(rel, found)):
            findings.extend(found)
    if compared == 0:
        findings.append("outputs: no file compared")
    return f"{compared} files", findings


def _remap_line(entry: RemapEntry, applied: set[str]) -> str:
    where, kind, operands = entry
    unused = (
        "unused "
        if kind in (RENAME_GROUP, ADD, CHANGE) and where not in applied
        else ""
    )
    return f"remap: {unused}{kind} {' '.join(operands)}"


def compare_trees(
    base: Path, head: Path, remap: Sequence[RemapEntry]
) -> tuple[int, str]:
    """Return the exit code and the Markdown report of comparing two trees under the
    remap declaration `remap`."""
    for side, tree in zip(SIDES, (base, head), strict=True):
        if not tree.is_dir():
            _fail(f"the {side} tree {tree} is not a directory")
    renames = [
        (where, operands[0], operands[1])
        for where, kind, operands in remap
        if kind == RENAME_GROUP
    ]
    additions = _Additions(remap)
    changes = _Changes(remap)
    facts_compared, facts_findings, applied = _compare_facts(
        base, head, renames, additions
    )
    layers = {
        "facts": (facts_compared, facts_findings),
        "parity": _compare_parity(base, head, additions),
        "outputs": _compare_outputs(base, head, additions, changes),
    }
    findings = [line for layer in layers.values() if layer for line in layer[1]]
    code = 1 if findings else 0
    rows = [
        f"| {name} | {layer[0] if layer else 'absent'} |"
        for name, layer in layers.items()
    ]
    if code:
        verdict = "The trees differ, or a layer compared nothing."
    elif additions.declared or changes.declared:
        declared_kinds = " and ".join(
            name
            for name, items in (
                ("additions", additions.declared),
                ("changes", changes.declared),
            )
            if items
        )
        verdict = f"The trees differ only by declared {declared_kinds}."
    else:
        verdict = "No difference."
    body = "\n".join(findings) if findings else "(none)"
    used = applied | additions.used | changes.used
    declared = [_remap_line(entry, used) for entry in remap]
    report = "\n".join(
        [
            "# Differential comparison",
            "",
            f"- base: `{base}`",
            f"- head: `{head}`",
            "",
            *(["```text", *declared, "```", ""] if declared else []),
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
            *(
                ["## Declared additions", "", "```text", *additions.declared, "```", ""]
                if additions.declared
                else []
            ),
            *(
                ["## Declared changes", "", "```text", *changes.declared, "```", ""]
                if changes.declared
                else []
            ),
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
_FIXTURE_RENAME = ("lp.objective", "lp.objective_v2")
_FIXTURE_RENAME_CASES = ("declared_rename", "undeclared_rename")
_FIXTURE_ADDITION_CASES = ("declared_addition", "undeclared_addition")
_FIXTURE_CHANGE_CASES = ("declared_change", "undeclared_change")
_FIXTURE_CHANGED_OUTPUT = "training/dictionaries/variables.csv"
_FIXTURE_ADDED_GROUP = "lp.loads"
_FIXTURE_ADDED_PARITY = "S01"
_FIXTURE_REMAPS = {
    "declared_rename": f"{RENAME_GROUP} {' '.join(_FIXTURE_RENAME)}\n",
    "declared_addition": "".join(
        f"{ADD} {entry}\n"
        for entry in (
            f"facts {_FIXTURE_ADDED_GROUP}",
            f"parity */{_FIXTURE_ADDED_PARITY}",
            "outputs */simulation/loads/*",
        )
    ),
    "declared_change": f"{CHANGE} {CHANGE_LAYER} {_FIXTURE_CHANGED_OUTPUT}\n",
}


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
            name = group
            if edit in _FIXTURE_RENAME_CASES and group == _FIXTURE_RENAME[0]:
                name = _FIXTURE_RENAME[1]
            lines.append(f"{name}\t{8 * len(group)}\t{_digest(seed)}")
        if edit in _FIXTURE_ADDITION_CASES:
            seed = f"{key} {_FIXTURE_ADDED_GROUP}"
            lines.append(f"{_FIXTURE_ADDED_GROUP}\t8\t{_digest(seed)}")
        name = key.replace("/", KEY_SEPARATOR_IN_FILE_NAME) + ".txt"
        (facts_dir / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_fixture_parity(parity_dir: Path, edit: str | None) -> None:
    parity_dir.mkdir(parents=True)
    labels: tuple[str, ...] = _FIXTURE_GOLDEN_CASES
    if edit in _FIXTURE_ADDITION_CASES:
        labels += (_FIXTURE_ADDED_PARITY,)
    for label in labels:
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
    variables = b"name,unit\ngeneration,MW\n"
    if edit in _FIXTURE_CHANGE_CASES:
        variables += b"load,MW\n"
    _write_bytes(deck / _FIXTURE_CHANGED_OUTPUT, variables)
    if edit in _FIXTURE_ADDITION_CASES:
        _write_json(deck / "simulation" / "loads" / "summary.json", {"loads": 2})


def _write_fixture_tree(tree: Path, case: str, *, head: bool) -> None:
    edit = case if head else None
    _write_fixture_facts(tree / "facts", edit)
    _write_fixture_parity(tree / "parity" / "highs", edit)
    outputs = tree / "outputs"
    outputs.mkdir()
    if case != "empty":
        _write_fixture_outputs(outputs / _FIXTURE_DECKS[0], edit)


def build_fixture_pair(root: Path, case: str) -> tuple[Path, Path, Path]:
    """Write the base and head trees of fixture `case` under `root`, and the remap
    declaration their comparison reads; return the three paths."""
    if case not in FIXTURE_EXIT_CODES:
        raise ValueError(f"unknown fixture case {case!r}")
    base, head, remap = root / "base", root / "head", root / "differential-remap.txt"
    _write_fixture_tree(base, case, head=False)
    _write_fixture_tree(head, case, head=True)
    remap.write_text(_FIXTURE_REMAPS.get(case, ""), encoding="utf-8")
    return base, head, remap


def _verify() -> int:
    failed = False
    with tempfile.TemporaryDirectory(prefix="differential-verify-") as scratch:
        for case, expected in FIXTURE_EXIT_CODES.items():
            base, head, remap = build_fixture_pair(Path(scratch) / case, case)
            code, report = compare_trees(base, head, read_remap(remap, required=True))
            if code == expected:
                print(f"ok {case} (exit {code})")
            else:
                failed = True
                print(f"FAIL {case} (exit {code}, expected {expected})")
                print(report, end="")
    return 1 if failed else 0


def _list_overlays(remap: Sequence[RemapEntry]) -> int:
    for _, kind, operands in remap:
        if kind == OVERLAY:
            print(operands[0])
    return 0


def _compare_and_report(
    base: Path, head: Path, out: Path | None, remap: Sequence[RemapEntry]
) -> int:
    code, report = compare_trees(base, head, remap)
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
        "--remap",
        type=Path,
        metavar="FILE",
        help="read the remap declaration from FILE, not the one next to this script",
    )
    parser.add_argument(
        "--list-overlays",
        action="store_true",
        help="validate the remap declaration and print its overlay paths, one per line",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="compare every built-in fixture pair and check its exit code",
    )
    args = parser.parse_args(argv)
    tree_options = (args.base, args.head, args.out)
    has_tree_option = any(option is not None for option in tree_options)
    if args.verify and (
        has_tree_option or args.remap is not None or args.list_overlays
    ):
        parser.error("--verify takes no other option")
    if args.list_overlays and has_tree_option:
        parser.error("--list-overlays takes no option but --remap")
    if not (args.verify or args.list_overlays) and (
        args.base is None or args.head is None
    ):
        parser.error(
            "--base and --head are required unless --verify or --list-overlays is given"
        )
    try:
        if args.verify:
            return _verify()
        remap = read_remap(args.remap or REMAP_FILE, required=args.remap is not None)
        if args.list_overlays:
            return _list_overlays(remap)
        return _compare_and_report(args.base, args.head, args.out, remap)
    except OSError as err:
        _fail(f"I/O error: {err}")


if __name__ == "__main__":
    sys.exit(main())
