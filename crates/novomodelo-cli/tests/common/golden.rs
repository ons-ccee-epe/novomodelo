//! Whole-stream golden comparison for the CLI output tests: a byte-exact check
//! against `tests/goldens/<locale>/<name>` plus token masks for values that vary
//! between runs. A stream listed in [`EMPTY_STREAMS`] has no golden and must print nothing.
//! Std and `console` only, so a bin unit test can `#[path]`-include it.

#![allow(clippy::panic)]

use std::borrow::Cow;
use std::fs;
use std::io::ErrorKind;
use std::path::PathBuf;

const LOCALE_DIR: &str = if cfg!(feature = "pt-br") {
    "pt-br"
} else {
    "en"
};
const NEUTRAL_DIR: &str = "neutral";

/// The `.stdout` and `.stderr` goldens kept as no file because the run prints nothing on
/// that stream; any other missing golden fails, so a misspelled name cannot pass as empty.
pub const EMPTY_STREAMS: &[&str] = &[
    "e2e/clap-argument-conflict.stdout",
    "e2e/clap-argument-conflicts.stdout",
    "e2e/clap-argument-repeated.stdout",
    "e2e/clap-color-invalid.stdout",
    "e2e/clap-color-similar.stdout",
    "e2e/clap-invalid-utf8.stdout",
    "e2e/clap-missing-required.stdout",
    "e2e/clap-missing-subcommand-schema.stdout",
    "e2e/clap-missing-subcommand.stdout",
    "e2e/clap-missing-value.stdout",
    "e2e/clap-threads-above-max.stdout",
    "e2e/clap-threads-empty.stdout",
    "e2e/clap-threads-negative.stdout",
    "e2e/clap-threads-not-a-number.stdout",
    "e2e/clap-threads-too-large.stdout",
    "e2e/clap-threads-too-small.stdout",
    "e2e/clap-threads-zero-color.stdout",
    "e2e/clap-threads-zero.stdout",
    "e2e/clap-too-many-values.stdout",
    "e2e/clap-unexpected-positional.stdout",
    "e2e/clap-unknown-argument-double-dash.stdout",
    "e2e/clap-unknown-argument-similar.stdout",
    "e2e/clap-unknown-argument-subcommand-tip.stdout",
    "e2e/clap-unknown-argument.stdout",
    "e2e/clap-unknown-subcommand-similar.stdout",
    "e2e/clap-unknown-subcommand.stdout",
    "e2e/help-color.stderr",
    "e2e/help-help.stderr",
    "e2e/help-init-short.stderr",
    "e2e/help-init.stderr",
    "e2e/help-run-short.stderr",
    "e2e/help-run.stderr",
    "e2e/help-schema-export-short.stderr",
    "e2e/help-schema-export.stderr",
    "e2e/help-schema-short.stderr",
    "e2e/help-schema.stderr",
    "e2e/help-short.stderr",
    "e2e/help-subcommand.stderr",
    "e2e/help-validate-short.stderr",
    "e2e/help-validate.stderr",
    "e2e/help-version-short.stderr",
    "e2e/help-version.stderr",
    "e2e/help.stderr",
    "e2e/init-1dtoy.stdout",
    "e2e/init-list.stderr",
    "e2e/no-args.stdout",
    "e2e/run-1dtoy.stderr",
    "e2e/run-color-always.stderr",
    "e2e/schema-export.stdout",
    "e2e/validate-error-color.stderr",
    "e2e/validate-error.stderr",
    "e2e/validate-json-error.stderr",
    "e2e/validate-json-missing-case.stdout",
    "e2e/version.stderr",
];

/// Shape of the token a [`Rule::Erase`] anchor is followed by.
#[derive(Debug)]
pub enum Class {
    /// `2.06161e7` becomes `#.#####e#`.
    Sci,
    /// `12.345` and `-12.345` both become `#.###`; the sign is erased.
    Fixed,
    /// `42` becomes `#`.
    Int,
    /// `00:01:02` becomes `##:##:##`.
    Hms,
    /// `850ms`, `1.2s`, `1m 3s` or `1h 2m` becomes `<DURATION>`.
    Duration,
    /// The rest of the line becomes `<ERASED>`.
    Eol,
}

/// One masking step applied by [`normalize`].
pub enum Rule {
    /// Replaces every occurrence of a known value; the value must occur.
    Substitute {
        expected: String,
        placeholder: &'static str,
    },
    /// Masks the token after every occurrence of the anchor, which must occur.
    Erase {
        anchor: Cow<'static, str>,
        class: Class,
    },
    /// Replaces each run of consecutive `<label><n>/<total>` lines with one
    /// `<label><PROGRESS>` line, so the golden does not pin the run's length;
    /// at least one such line must occur.
    CollapseProgress { label: Cow<'static, str> },
}

/// Builds a [`Rule::Erase`] from the full label as the line prints it, indent
/// and padding included.
pub fn erase(anchor: impl Into<Cow<'static, str>>, class: Class) -> Rule {
    Rule::Erase {
        anchor: anchor.into(),
        class,
    }
}

/// Builds a [`Rule::Erase`] of the count a line prints: `rendered` is the line as the
/// catalog renders it with `count`, and the anchor is the text before that count.
pub fn erase_count(rendered: &str, count: u64) -> Rule {
    let Some((anchor, _)) = rendered.split_once(&count.to_string()) else {
        panic!("erase_count: {rendered:?} does not print the count {count}");
    };
    erase(anchor.to_owned(), Class::Int)
}

/// Builds a [`Rule::CollapseProgress`] from the log-mode line label.
pub fn collapse_progress(label: impl Into<Cow<'static, str>>) -> Rule {
    Rule::CollapseProgress {
        label: label.into(),
    }
}

/// Applies `rules` in order, panicking when a rule finds nothing to mask.
pub fn normalize(text: &str, rules: &[Rule]) -> String {
    rules.iter().fold(text.to_owned(), |text, rule| match rule {
        Rule::Substitute {
            expected,
            placeholder,
        } => {
            assert!(
                text.contains(expected.as_str()),
                "Substitute value {expected:?} occurs nowhere in the text"
            );
            text.replace(expected.as_str(), placeholder)
        }
        Rule::Erase { anchor, class } => erase_tokens(&text, anchor, class),
        Rule::CollapseProgress { label } => collapse_progress_lines(&text, label),
    })
}

/// The first line (1-based) where the two texts differ, with each side's line
/// (`None` when that side ends first); `None` when they are byte-identical.
pub fn compare<'a>(
    golden: &'a str,
    actual: &'a str,
) -> Option<(usize, Option<&'a str>, Option<&'a str>)> {
    if golden == actual {
        return None;
    }
    let mut golden_lines = golden.split('\n');
    let mut actual_lines = actual.split('\n');
    (1..).find_map(|line| {
        let (golden_line, actual_line) = (golden_lines.next(), actual_lines.next());
        (golden_line != actual_line).then_some((line, golden_line, actual_line))
    })
}

/// Joins `cases` into one `# case: <name>` block each, with ANSI styling stripped.
pub fn render_cases(cases: &[(&str, Vec<String>)]) -> String {
    let text = cases
        .iter()
        .map(|(name, lines)| format!("# case: {name}\n{}", lines.join("\n")))
        .collect::<Vec<_>>()
        .join("\n\n");
    format!("{}\n", console::strip_ansi_codes(&text))
}

/// Asserts `actual` equals `tests/goldens/<locale>/<rel>`.
pub fn assert_golden(rel: &str, actual: &str) {
    assert_against(LOCALE_DIR, rel, actual);
}

/// Asserts `actual` equals `tests/goldens/neutral/<rel>`, the output both
/// locale builds share.
pub fn assert_neutral(rel: &str, actual: &str) {
    assert_against(NEUTRAL_DIR, rel, actual);
}

fn assert_against(dir: &str, rel: &str, actual: &str) {
    let golden = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests")
        .join("goldens")
        .join(dir)
        .join(rel);
    let problem = match fs::read_to_string(&golden) {
        Err(err) if err.kind() == ErrorKind::NotFound && EMPTY_STREAMS.contains(&rel) => {
            if actual.is_empty() {
                return;
            }
            format!("{rel} is listed in EMPTY_STREAMS but the output is not empty")
        }
        Ok(expected) => match compare(&expected, actual) {
            None => return,
            Some((line, golden_line, actual_line)) => format!(
                "first difference at line {line}:\n  golden: {golden_line:?}\n  actual: {actual_line:?}"
            ),
        },
        Err(err) if err.kind() == ErrorKind::NotFound && actual.is_empty() => format!(
            "cannot read the golden: {err}; an empty stream without a golden must be listed in EMPTY_STREAMS"
        ),
        Err(err) => format!("cannot read the golden: {err}"),
    };
    let written = write_actual(dir, rel, actual);
    let golden_parent = golden.parent().unwrap_or(&golden);
    panic!(
        "golden mismatch for {}\n{problem}\nactual written to {}\nto bless after review: mkdir -p '{}' && cp '{}' '{}'",
        golden.display(),
        written.display(),
        golden_parent.display(),
        written.display(),
        golden.display(),
    );
}

fn write_actual(dir: &str, rel: &str, actual: &str) -> PathBuf {
    let target = std::env::var_os("CARGO_TARGET_DIR").map_or_else(
        || {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("..")
                .join("..")
                .join("target")
        },
        PathBuf::from,
    );
    let path = target.join("golden-actual").join(dir).join(rel);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .unwrap_or_else(|err| panic!("cannot create {}: {err}", parent.display()));
    }
    fs::write(&path, actual).unwrap_or_else(|err| panic!("cannot write {}: {err}", path.display()));
    path
}

fn erase_tokens(text: &str, anchor: &str, class: &Class) -> String {
    assert!(
        text.contains(anchor),
        "Erase anchor {anchor:?} ({class:?}) occurs nowhere in the text"
    );
    let mut out = String::with_capacity(text.len());
    let mut cursor = 0;
    for (start, _) in text.match_indices(anchor) {
        let end = start + anchor.len();
        let (len, masked) = mask_token(&text[end..], class).unwrap_or_else(|| {
            panic!(
                "Erase anchor {anchor:?} is not followed by a {class:?} token in line {:?}",
                line_at(text, start)
            )
        });
        out.push_str(&text[cursor..end]);
        out.push_str(&masked);
        cursor = end + len;
    }
    out.push_str(&text[cursor..]);
    out
}

fn collapse_progress_lines(text: &str, label: &str) -> String {
    let is_progress = |line: &str| {
        line.strip_prefix(label)
            .and_then(skip_digits)
            .is_some_and(|rest| rest.starts_with('/'))
    };
    let mut out = String::with_capacity(text.len());
    let mut in_run = false;
    let mut runs = 0;
    for line in text.split_inclusive('\n') {
        if is_progress(line) {
            if !in_run {
                runs += 1;
                out.push_str(label);
                out.push_str("<PROGRESS>\n");
            }
            in_run = true;
        } else {
            out.push_str(line);
            in_run = false;
        }
    }
    assert!(
        runs > 0,
        "CollapseProgress label {label:?} starts no `<n>/<total>` line in the text"
    );
    out
}

fn line_at(text: &str, at: usize) -> &str {
    let start = text[..at].rfind('\n').map_or(0, |newline| newline + 1);
    let end = text[at..]
        .find('\n')
        .map_or(text.len(), |newline| at + newline);
    &text[start..end]
}

/// The byte length of the `class` token at the start of `rest` and its mask,
/// or `None` when `rest` does not start with one.
fn mask_token(rest: &str, class: &Class) -> Option<(usize, String)> {
    let (after, masked) = match class {
        Class::Sci => {
            let unsigned = rest.strip_prefix(['-', '+']).unwrap_or(rest);
            let after_integer = skip_digits(unsigned)?;
            let after_mantissa = match after_integer.strip_prefix('.') {
                Some(fraction) => skip_digits(fraction)?,
                None => after_integer,
            };
            let exponent = after_mantissa.strip_prefix('e')?;
            let unsigned_exponent = exponent.strip_prefix(['-', '+']).unwrap_or(exponent);
            let after = skip_digits(unsigned_exponent)?;
            let mantissa = &rest[..rest.len() - after_mantissa.len()];
            let sign = &exponent[..exponent.len() - unsigned_exponent.len()];
            (after, format!("{}e{sign}#", hashes(mantissa)))
        }
        Class::Fixed => {
            let unsigned = rest.strip_prefix(['-', '+']).unwrap_or(rest);
            let fraction = skip_digits(unsigned)?.strip_prefix('.')?;
            let after = skip_digits(fraction)?;
            let digits = fraction.len() - after.len();
            (after, format!("#.{}", "#".repeat(digits)))
        }
        Class::Int => (skip_digits(rest)?, "#".to_owned()),
        Class::Hms => {
            let minutes = skip_digits(rest)?.strip_prefix(':')?;
            let seconds = skip_digits(minutes)?.strip_prefix(':')?;
            let after = skip_digits(seconds)?;
            (after, hashes(&rest[..rest.len() - after.len()]))
        }
        Class::Duration => {
            let unit = skip_digits(rest)?;
            let after = if let Some(after) = unit.strip_prefix("ms") {
                after
            } else if let Some(fraction) = unit.strip_prefix('.') {
                skip_digits(fraction)?.strip_prefix('s')?
            } else if let Some(seconds) = unit.strip_prefix("m ") {
                skip_digits(seconds)?.strip_prefix('s')?
            } else {
                skip_digits(unit.strip_prefix("h ")?)?.strip_prefix('m')?
            };
            (after, "<DURATION>".to_owned())
        }
        Class::Eol => {
            let line_end = rest.find('\n').unwrap_or(rest.len());
            if line_end == 0 {
                return None;
            }
            (&rest[line_end..], "<ERASED>".to_owned())
        }
    };
    Some((rest.len() - after.len(), masked))
}

/// `s` without its leading run of ASCII digits; `None` when it has none.
fn skip_digits(s: &str) -> Option<&str> {
    let rest = s.trim_start_matches(|c: char| c.is_ascii_digit());
    (rest.len() < s.len()).then_some(rest)
}

fn hashes(s: &str) -> String {
    s.chars()
        .map(|c| if c.is_ascii_digit() { '#' } else { c })
        .collect()
}
