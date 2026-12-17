//! Behaviour of the registry coverage checks in `novomodelo_core::test_support::sample_coverage`.

// Rationale: fixture payloads are read only by the derived `Debug`, which dead-code analysis ignores.
#![allow(dead_code)]

use novomodelo_core::test_support::sample_coverage::{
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
#[should_panic(expected = "duplicate sample name `UnknownColumnSuggestion`")]
fn a_prefix_related_name_is_reported() {
    assert_samples_cover(
        FAMILY_SOURCE,
        "Family",
        &[
            ("UnknownColumnSuggestion", unknown_column()),
            ("UnknownColumnSuggestion", unknown_column_suggestion()),
        ],
    );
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
