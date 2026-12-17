#!/usr/bin/env python3
"""Show the English and pt-BR CLI output goldens side by side.

Reporting tool (not a CI gate) for reviewing the translated terminal text. It
pairs `crates/novomodelo-cli/tests/goldens/en/<rel>` with `.../pt-br/<rel>` and
prints line N of one beside line N of the other; each pt-BR golden keeps the
English layout, so the two sides align. A missing `.stdout`/`.stderr` golden is
an empty stream, as in the test harness. ANSI styling is stripped for display.

    python3 scripts/i18n/compare_goldens.py                      # every pair
    python3 scripts/i18n/compare_goldens.py --filter 'e2e/help*'  # one group
    python3 scripts/i18n/compare_goldens.py --changed origin/main # changed since a ref
    python3 scripts/i18n/compare_goldens.py --untranslated        # English residue only
    python3 scripts/i18n/compare_goldens.py --format md > review.md

`--untranslated` lists lines identical in both locales that still hold an
English word once the never-translated tokens of `.claude/rules/cli-i18n.md`
(flags, placeholders, quoted values, paths and identifiers, command lines)
are removed; compare what it lists with the "Text that stays in English"
section of `crates/novomodelo-cli/README.md`.

Exit codes: 0 report written, 1 a pair is misaligned (a golden exists in one
locale only, or the line counts differ), 2 bad arguments or git failure.
"""

from __future__ import annotations

import argparse
import fnmatch
import itertools
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
GOLDENS = REPO / "crates" / "novomodelo-cli" / "tests" / "goldens"
LOCALES = ("en", "pt-br")
STREAM_SUFFIXES = (".stdout", ".stderr")

ANSI = re.compile(r"\x1b\[[0-9;]*m")
NEVER_TRANSLATED = re.compile(
    r"'[^']*'"  # quoted values and commands
    r"|<[^>]*>|\[[^\]]*\]"  # placeholders, [OPTIONS]
    r"|--?[A-Za-z][\w-]*"  # flags
    r"|\S*[/._#\d]\S*"  # paths, identifiers, numbers, masks
    r"|\b[A-Z][A-Z_]+\b"  # NOVOMODELO, OPTIONS
)
COMMANDS = {
    "novomodelo",
    "init",
    "run",
    "validate",
    "schema",
    "export",
    "version",
    "help",
}
WORD = re.compile(r"[^\W\d_]{2,}")


def golden_paths() -> set[str]:
    return {
        path.relative_to(GOLDENS / locale).as_posix()
        for locale in LOCALES
        for path in (GOLDENS / locale).rglob("*")
        if path.is_file() and path.name != "README.md"
    }


def changed_paths(ref: str) -> set[str]:
    def git(*args: str) -> list[str]:
        result = subprocess.run(
            ["git", *args], cwd=REPO, capture_output=True, text=True, check=False
        )
        if result.returncode != 0:
            print(
                f"git {' '.join(args)} failed: {result.stderr.strip()}", file=sys.stderr
            )
            sys.exit(2)
        return result.stdout.splitlines()

    scope = GOLDENS.relative_to(REPO).as_posix()
    names = git("diff", "--merge-base", "--name-only", ref, "--", scope)
    names += git("ls-files", "--others", "--exclude-standard", "--", scope)
    rels = set()
    for name in names:
        parts = Path(name).relative_to(scope).parts
        if parts[0] in LOCALES and parts[-1] != "README.md":
            rels.add(Path(*parts[1:]).as_posix())
    return rels


def read_lines(locale: str, rel: str) -> list[str] | None:
    path = GOLDENS / locale / rel
    if not path.is_file():
        return [] if rel.endswith(STREAM_SUFFIXES) else None
    return ANSI.sub("", path.read_text(encoding="utf-8")).splitlines()


def is_untranslated(en: str, pt: str) -> bool:
    if (
        en != pt
        or en.startswith("# case:")
        or en.lstrip().startswith(("->", "novomodelo "))
    ):
        return False
    words = WORD.findall(NEVER_TRANSLATED.sub(" ", en))
    return any(word.lower() not in COMMANDS for word in words)


def clip(text: str, width: int) -> str:
    return text if len(text) <= width else text[: width - 1] + "…"


def render_text(rel: str, rows: list[tuple[str, str]], width: int) -> str:
    column = max((width - 3) // 2, 20)
    lines = [f"== {rel} ".ljust(width, "=")]
    lines += [
        f"{clip(en, column).ljust(column)} │ {clip(pt, column)}" for en, pt in rows
    ]
    return "\n".join(lines)


def render_md(rel: str, rows: list[tuple[str, str]]) -> str:
    def cell(text: str) -> str:
        escaped = text.replace("|", "\\|")
        runs = re.findall(r"`+", text)
        fence = "`" * (max(map(len, runs), default=0) + 1)
        return f"{fence} {escaped} {fence}" if text.strip() else ""

    lines = [f"### `{rel}`", "", "| en | pt-BR |", "| --- | --- |"]
    lines += [f"| {cell(en)} | {cell(pt)} |" for en, pt in rows]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--filter", help="glob on the path below the locale dir, e.g. 'e2e/clap-*'"
    )
    parser.add_argument(
        "--changed", metavar="REF", help="only goldens changed since this git ref"
    )
    parser.add_argument(
        "--untranslated", action="store_true", help="only English residue lines"
    )
    parser.add_argument("--format", choices=("text", "md"), default="text")
    parser.add_argument(
        "--width", type=int, default=shutil.get_terminal_size((160, 24)).columns
    )
    args = parser.parse_args()

    rels = changed_paths(args.changed) if args.changed else golden_paths()
    if args.filter:
        rels = {rel for rel in rels if fnmatch.fnmatch(rel, args.filter)}

    misaligned = []
    blocks = []
    for rel in sorted(rels):
        if not any((GOLDENS / locale / rel).is_file() for locale in LOCALES):
            continue
        en, pt = read_lines("en", rel), read_lines("pt-br", rel)
        if en is None or pt is None:
            misaligned.append(f"{rel}: only in {'pt-br' if en is None else 'en'}")
            continue
        if len(en) != len(pt):
            misaligned.append(f"{rel}: {len(en)} en lines, {len(pt)} pt-br lines")
        rows = list(itertools.zip_longest(en, pt, fillvalue=""))
        if args.untranslated:
            rows = [(e, p) for e, p in rows if is_untranslated(e, p)]
        if rows or not args.untranslated:
            blocks.append(
                render_md(rel, rows)
                if args.format == "md"
                else render_text(rel, rows, args.width)
            )

    print(("\n" if args.format == "md" else "\n\n").join(blocks))
    for problem in misaligned:
        print(f"misaligned: {problem}", file=sys.stderr)
    return 1 if misaligned else 0


if __name__ == "__main__":
    sys.exit(main())
