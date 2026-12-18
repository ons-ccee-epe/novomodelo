//! Reads an enum's variants from its rustfmt-formatted source and checks that a
//! `samples()` registry builds one sample per variant, each under a name that
//! carries that variant.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Debug;

/// The variant names of `pub enum <enum_name>` in `source`, in declaration order.
///
/// # Panics
///
/// When `source` has no `pub enum <enum_name> {` line, or the enum declares no
/// variant.
#[must_use]
pub fn declared_variants(source: &str, enum_name: &str) -> Vec<String> {
    let header = format!("pub enum {enum_name} {{");
    assert!(
        source.lines().any(|line| line == header),
        "`{enum_name}`: no `pub enum {enum_name} {{` line in the source"
    );
    let variants: Vec<String> = source
        .lines()
        .skip_while(|line| *line != header)
        .skip(1)
        .take_while(|line| *line != "}")
        .filter_map(|line| {
            let name = line.strip_prefix("    ")?;
            name.starts_with(|c: char| c.is_ascii_uppercase()).then(|| {
                name.chars()
                    .take_while(char::is_ascii_alphanumeric)
                    .collect()
            })
        })
        .collect();
    assert!(!variants.is_empty(), "`{enum_name}`: no variant found");
    variants
}

/// Checks a flat registry: unique names, sample variants equal to the declared
/// variants, and a name segment (split on `::` and `.`, one trailing `(…)`
/// removed) equal to the variant its sample builds.
///
/// # Panics
///
/// When `samples` is empty, a name repeats, the sampled variants differ from
/// the declared ones, or a name has no segment equal to its sample's variant.
pub fn assert_samples_cover<N: AsRef<str>, T: Debug>(
    source: &str,
    enum_name: &str,
    samples: &[(N, T)],
) {
    let texts = debug_texts(enum_name, samples);
    let mut seen = BTreeSet::new();
    for (name, _) in samples {
        let name = name.as_ref();
        assert!(
            seen.insert(name),
            "`{enum_name}`: duplicate sample name `{name}`"
        );
    }
    assert_same_variants(source, enum_name, &texts);
    for ((name, _), text) in samples.iter().zip(&texts) {
        let (name, variant) = (name.as_ref(), variant_of(text));
        assert!(
            name_segments(name).any(|segment| segment == variant),
            "`{enum_name}`: sample `{name}` builds `{variant}`, and no segment of its name equals it"
        );
    }
}

/// Checks, on top of [`assert_samples_cover`], that the names are the bare
/// declared variants in declaration order.
///
/// # Panics
///
/// When [`assert_samples_cover`] does, or the names differ from the declared
/// variants or from their order.
pub fn assert_samples_in_declaration_order<N: AsRef<str>, T: Debug>(
    source: &str,
    enum_name: &str,
    samples: &[(N, T)],
) {
    assert_samples_cover(source, enum_name, samples);
    let names: Vec<&str> = samples.iter().map(|(name, _)| name.as_ref()).collect();
    assert_eq!(
        names,
        declared_variants(source, enum_name),
        "`{enum_name}`: the sample names are not the declared variants in declaration order"
    );
}

/// Checks an aggregate registry whose names cannot meet the strict rule of
/// [`assert_samples_cover`]; `reason` says why. Pairs of name and variant are
/// unique, and each name has a segment that, lowercased with `_` removed,
/// equals or extends an identifier of its sample's `Debug` text outside string
/// and char literals. An extension is refused when the segment is itself an
/// identifier of the registry: one carried by some sample, or a declared variant.
///
/// # Panics
///
/// When `reason` is blank, `samples` is empty, the sampled variants differ from
/// the declared ones, a name and variant pair repeats, or a name is refused.
pub fn assert_aggregate_samples_cover<N: AsRef<str>, T: Debug>(
    source: &str,
    enum_name: &str,
    samples: &[(N, T)],
    reason: &str,
) {
    assert!(
        !reason.trim().is_empty(),
        "`{enum_name}`: a relaxed call must state why the registry cannot be strict"
    );
    let texts = debug_texts(enum_name, samples);
    assert_same_variants(source, enum_name, &texts);
    let mut seen = BTreeSet::new();
    for ((name, _), text) in samples.iter().zip(&texts) {
        let (name, variant) = (name.as_ref(), variant_of(text));
        assert!(
            seen.insert((name, variant)),
            "`{enum_name}`: duplicate sample `{name}` for `{variant}`"
        );
    }
    let per_sample: Vec<Vec<&str>> = texts.iter().map(|text| identifiers(text)).collect();
    let declared = declared_variants(source, enum_name);
    let known: BTreeMap<String, &str> = per_sample
        .iter()
        .flatten()
        .copied()
        .chain(declared.iter().map(String::as_str))
        .map(|identifier| (normalised(identifier), identifier))
        .collect();
    for ((name, _), found) in samples.iter().zip(&per_sample) {
        let name = name.as_ref();
        let refusal = aggregate_refusal(name, found, &known);
        assert!(
            refusal.is_none(),
            "`{enum_name}`: sample `{name}` has the identifiers {found:?}; {}",
            refusal.unwrap_or_default()
        );
    }
}

fn debug_texts<N, T: Debug>(enum_name: &str, samples: &[(N, T)]) -> Vec<String> {
    assert!(!samples.is_empty(), "`{enum_name}`: no samples");
    samples
        .iter()
        .map(|(_, value)| format!("{value:?}"))
        .collect()
}

fn variant_of(text: &str) -> &str {
    let end = text
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(text.len());
    &text[..end]
}

fn assert_same_variants(source: &str, enum_name: &str, texts: &[String]) {
    let declared = declared_variants(source, enum_name);
    let declared: BTreeSet<&str> = declared.iter().map(String::as_str).collect();
    let sampled: BTreeSet<&str> = texts.iter().map(String::as_str).map(variant_of).collect();
    let uncovered: Vec<_> = declared.difference(&sampled).collect();
    let undeclared: Vec<_> = sampled.difference(&declared).collect();
    assert!(
        uncovered.is_empty() && undeclared.is_empty(),
        "`{enum_name}`: declared variants with no sample: {uncovered:?}; sampled variants not declared: {undeclared:?}"
    );
}

fn name_segments(name: &str) -> impl Iterator<Item = &str> {
    name.split("::")
        .flat_map(|part| part.split('.'))
        .map(|segment| {
            segment
                .strip_suffix(')')
                .and_then(|head| head.split_once('('))
                .map_or(segment, |(case, _)| case)
        })
}

fn normalised(text: &str) -> String {
    text.replace('_', "").to_lowercase()
}

fn identifiers(text: &str) -> Vec<&str> {
    let mut found = Vec::new();
    let mut literal: Option<char> = None;
    let mut escaped = false;
    let mut start = None;
    for (at, c) in text.char_indices().chain([(text.len(), ' ')]) {
        if literal.is_none() && (c.is_ascii_alphanumeric() || c == '_') {
            start.get_or_insert(at);
        } else if let Some(from) = start.take() {
            let run = &text[from..at];
            if run.starts_with(|first: char| first.is_ascii_uppercase()) {
                found.push(run);
            }
        }
        match literal {
            Some(_) if escaped => escaped = false,
            Some(_) if c == '\\' => escaped = true,
            Some(quote) if c == quote => literal = None,
            None if c == '"' || c == '\'' => literal = Some(c),
            _ => {}
        }
    }
    found
}

fn aggregate_refusal(name: &str, found: &[&str], known: &BTreeMap<String, &str>) -> Option<String> {
    let keys: Vec<String> = found.iter().map(|id| normalised(id)).collect();
    let mut refusal = "no segment of its name equals or extends one of them".to_owned();
    for segment in name_segments(name) {
        let key = normalised(segment);
        if keys.contains(&key) {
            return None;
        }
        if keys.iter().any(|prefix| key.starts_with(prefix)) {
            match known.get(&key) {
                Some(other) => {
                    refusal = format!(
                        "segment `{segment}` extends one of them but equals the identifier `{other}` of the registry"
                    );
                }
                None => return None,
            }
        }
    }
    Some(refusal)
}

#[cfg(test)]
#[expect(
    dead_code,
    reason = "fixture payloads are read only by the derived `Debug`, which dead-code analysis ignores"
)]
mod tests {
    use super::{
        assert_aggregate_samples_cover, assert_samples_cover, assert_samples_in_declaration_order,
        declared_variants,
    };

    #[derive(Debug)]
    enum Shape {
        Circle,
        Square(u32),
        Triangle { side: u32 },
    }

    const SHAPE_SOURCE: &str = "\
/// A different enum that precedes the one under test.
pub enum Preceding {
    Circle,
}

/// The shapes.
#[derive(Debug)]
pub enum Shape {
    /// A round shape.
    Circle,
    #[allow(clippy::enum_variant_names)]
    Square(u32),
    /// A three-sided shape.
    Triangle {
        /// The length of one side.
        side: u32,
    },
}

pub enum Following {
    Hexagon,
}
";

    fn shape_samples() -> Vec<(&'static str, Shape)> {
        vec![
            ("Shape::Circle", Shape::Circle),
            ("family.Square", Shape::Square(2)),
            ("Shape::Triangle(Wide)", Shape::Triangle { side: 3 }),
        ]
    }

    #[derive(Debug)]
    enum Family {
        UnknownColumn {
            column: &'static str,
        },
        UnknownColumnSuggestion {
            column: &'static str,
            suggestion: &'static str,
        },
    }

    const FAMILY_SOURCE: &str = "\
/// Why a column failed.
#[derive(Debug)]
pub enum Family {
    /// The column is absent.
    UnknownColumn {
        /// The column.
        column: &'static str,
    },
    /// The column is absent and a close one exists.
    #[allow(clippy::enum_variant_names)]
    UnknownColumnSuggestion {
        /// The column.
        column: &'static str,
        /// The close column.
        suggestion: &'static str,
    },
}
";

    fn unknown_column() -> Family {
        Family::UnknownColumn { column: "a" }
    }

    fn unknown_column_suggestion() -> Family {
        Family::UnknownColumnSuggestion {
            column: "a",
            suggestion: "b",
        }
    }

    #[derive(Debug)]
    enum Leaf {
        UnexpectedJoinCharacter,
    }

    #[derive(Debug)]
    struct Finding {
        fragment: &'static str,
        reason: Leaf,
    }

    #[derive(Debug)]
    enum Outer {
        Column(Family),
        Header(Family),
        Expression(Finding),
        Wrapper { positioned: bool },
    }

    const OUTER_SOURCE: &str = "\
/// The aggregate of the families.
#[derive(Debug)]
pub enum Outer {
    /// A column problem.
    Column(Family),
    Header(Family),
    #[allow(clippy::large_enum_variant)]
    Expression(Finding),
    /// A wrapped value.
    Wrapper {
        /// Whether a position is known.
        positioned: bool,
    },
}
";

    const REASON: &str = "wraps the family enum in two arms";

    fn outer_samples() -> Vec<(&'static str, Outer)> {
        vec![
            ("UnknownColumn", Outer::Column(unknown_column())),
            (
                "header.UnknownColumnSuggestion",
                Outer::Header(unknown_column_suggestion()),
            ),
            (
                "UnexpectedJoinCharacter",
                Outer::Expression(Finding {
                    fragment: "a+",
                    reason: Leaf::UnexpectedJoinCharacter,
                }),
            ),
            ("WrapperWithPosition", Outer::Wrapper { positioned: true }),
            (
                "WrapperWithoutPosition",
                Outer::Wrapper { positioned: false },
            ),
            ("UnknownColumn", Outer::Header(unknown_column())),
            ("Inner::Column", Outer::Column(unknown_column())),
        ]
    }

    #[derive(Debug)]
    enum Labelled {
        Named(&'static str),
        Unnamed { index: u32 },
    }

    const LABELLED_SOURCE: &str = "\
/// A label or its absence.
#[derive(Debug)]
pub enum Labelled {
    /// The label.
    Named(&'static str),
    #[allow(clippy::enum_variant_names)]
    Unnamed {
        /// The position instead.
        index: u32,
    },
}
";

    #[test]
    fn declared_variants_reads_the_variants_in_declaration_order() {
        assert_eq!(
            declared_variants(SHAPE_SOURCE, "Shape"),
            ["Circle", "Square", "Triangle"]
        );
        assert_eq!(
            declared_variants(FAMILY_SOURCE, "Family"),
            ["UnknownColumn", "UnknownColumnSuggestion"]
        );
    }

    #[test]
    #[should_panic(expected = "no `pub enum")]
    fn declared_variants_reports_a_missing_enum() {
        let _ = declared_variants(SHAPE_SOURCE, "Missing");
    }

    #[test]
    fn a_registry_with_a_sample_per_variant_passes() {
        assert_samples_cover(SHAPE_SOURCE, "Shape", &shape_samples());
        assert_samples_cover(
            FAMILY_SOURCE,
            "Family",
            &[
                ("UnknownColumn", unknown_column()),
                ("UnknownColumnSuggestion", unknown_column_suggestion()),
            ],
        );
    }

    #[test]
    #[should_panic(expected = "declared variants with no sample: [\"Triangle\"]")]
    fn a_missing_variant_is_reported() {
        let mut samples = shape_samples();
        samples.pop();
        assert_samples_cover(SHAPE_SOURCE, "Shape", &samples);
    }

    #[test]
    #[should_panic(expected = "sampled variants not declared: [\"Triangle\"]")]
    fn an_undeclared_variant_is_reported() {
        let source = SHAPE_SOURCE.replace("Triangle {", "Quadrangle {");
        assert_samples_cover(&source, "Shape", &shape_samples());
    }

    #[test]
    #[should_panic(expected = "`Shape`: duplicate sample name `Shape::Circle`")]
    fn a_duplicate_name_is_reported() {
        let mut samples = shape_samples();
        samples[1].0 = "Shape::Circle";
        assert_samples_cover(SHAPE_SOURCE, "Shape", &samples);
    }

    #[test]
    #[should_panic(expected = "sample `Shape::Circle` builds `Square`")]
    fn a_sample_named_for_another_variant_is_reported() {
        let mut samples = shape_samples();
        samples[0].1 = Shape::Square(1);
        samples[1].1 = Shape::Circle;
        assert_samples_cover(SHAPE_SOURCE, "Shape", &samples);
    }

    #[test]
    #[should_panic(expected = "sample `UnknownColumnSuggestion` builds `UnknownColumn`")]
    fn a_prefix_related_name_with_unique_names_is_reported() {
        assert_samples_cover(
            FAMILY_SOURCE,
            "Family",
            &[
                ("UnknownColumnSuggestion", unknown_column()),
                (
                    "family.UnknownColumnSuggestion",
                    unknown_column_suggestion(),
                ),
            ],
        );
    }

    #[test]
    fn a_registry_of_bare_names_in_declaration_order_passes() {
        assert_samples_in_declaration_order(
            FAMILY_SOURCE,
            "Family",
            &[
                ("UnknownColumn", unknown_column()),
                ("UnknownColumnSuggestion", unknown_column_suggestion()),
            ],
        );
    }

    #[test]
    #[should_panic(expected = "not the declared variants in declaration order")]
    fn a_registry_out_of_declaration_order_is_reported() {
        assert_samples_in_declaration_order(
            FAMILY_SOURCE,
            "Family",
            &[
                ("UnknownColumnSuggestion", unknown_column_suggestion()),
                ("UnknownColumn", unknown_column()),
            ],
        );
    }

    #[test]
    fn an_aggregate_accepts_leaf_and_prefixed_names() {
        assert_aggregate_samples_cover(OUTER_SOURCE, "Outer", &outer_samples(), REASON);
    }

    #[test]
    #[should_panic(expected = "equals the identifier `UnknownColumnSuggestion` of the registry")]
    fn an_aggregate_rejects_a_prefix_name_that_another_sample_builds() {
        let mut samples = outer_samples();
        samples[0].0 = "UnknownColumnSuggestion";
        assert_aggregate_samples_cover(OUTER_SOURCE, "Outer", &samples, REASON);
    }

    #[test]
    #[should_panic(expected = "must state why")]
    fn an_aggregate_call_needs_a_reason() {
        assert_aggregate_samples_cover(OUTER_SOURCE, "Outer", &outer_samples(), "  ");
    }

    #[test]
    #[should_panic(expected = "no segment of its name equals or extends one of them")]
    fn a_name_inside_a_string_literal_does_not_count() {
        assert_aggregate_samples_cover(
            LABELLED_SOURCE,
            "Labelled",
            &[
                ("Label", Labelled::Named("Label")),
                ("Unnamed", Labelled::Unnamed { index: 0 }),
            ],
            REASON,
        );
    }
}
