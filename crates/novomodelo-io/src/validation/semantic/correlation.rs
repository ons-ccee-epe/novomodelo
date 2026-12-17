//! Layer 5b — correlation-domain semantic validation.

use std::fmt;

use super::super::{
    ValidationContext,
    referential::EntityLocator,
    rules::{self, ValidationRule},
    schema::ParsedData,
};
use super::CORR_TOLERANCE;

// ── CorrelationDiagnostic ─────────────────────────────────────────────────────

/// A finding of the correlation semantic checks; the variants carry the values its message
/// is built from, and the `Display` text is the English rendering. `index`, `row` and
/// `column` are 0-based matrix positions.
#[derive(Debug, Clone, PartialEq)]
pub enum CorrelationDiagnostic {
    /// A diagonal entry of a correlation matrix differs from 1.0.
    DiagonalNotOne {
        /// Correlation group name.
        group: String,
        /// Row and column of the entry (the same on the diagonal).
        index: usize,
        /// The entry.
        value: f64,
        /// Tolerance on the entry.
        tolerance: f64,
    },
    /// An off-diagonal entry of a correlation matrix lies outside `[-1.0, 1.0]`.
    OffDiagonalOutOfRange {
        /// Correlation group name.
        group: String,
        /// Row of the entry.
        row: usize,
        /// Column of the entry.
        column: usize,
        /// The entry.
        value: f64,
    },
    /// A correlation matrix is not symmetric.
    NotSymmetric {
        /// Correlation group name.
        group: String,
        /// Row of the entry in the upper triangle.
        row: usize,
        /// Column of the entry in the upper triangle.
        column: usize,
        /// The entry at `(row, column)`.
        value: f64,
        /// The mirrored entry at `(column, row)`.
        mirrored_value: f64,
        /// Tolerance on the difference.
        tolerance: f64,
    },
    /// A correlation group mixes entity types.
    MixedEntityTypes {
        /// Correlation group name.
        group: String,
        /// Id of the group's first entity.
        first_entity_id: i32,
        /// Entity type of the group's first entity.
        first_entity_type: String,
        /// Id of the first entity whose type differs.
        entity_id: i32,
        /// Entity type of that entity.
        entity_type: String,
    },
}

impl CorrelationDiagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::DiagonalNotOne { .. } => &rules::SEMANTIC_CORRELATION_DIAGONAL,
            Self::OffDiagonalOutOfRange { .. } => &rules::SEMANTIC_CORRELATION_OFF_DIAGONAL_RANGE,
            Self::NotSymmetric { .. } => &rules::SEMANTIC_CORRELATION_ASYMMETRIC,
            Self::MixedEntityTypes { .. } => &rules::SEMANTIC_CORRELATION_MIXED_ENTITY_TYPES,
        }
    }

    /// One finding per variant, named by the variant.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "DiagonalNotOne",
                Self::DiagonalNotOne {
                    group: "Basin".to_string(),
                    index: 1,
                    value: 0.9,
                    tolerance: CORR_TOLERANCE,
                },
            ),
            (
                "OffDiagonalOutOfRange",
                Self::OffDiagonalOutOfRange {
                    group: "Basin".to_string(),
                    row: 0,
                    column: 1,
                    value: 1.5,
                },
            ),
            (
                "NotSymmetric",
                Self::NotSymmetric {
                    group: "Basin".to_string(),
                    row: 0,
                    column: 1,
                    value: 0.8,
                    mirrored_value: 0.5,
                    tolerance: CORR_TOLERANCE,
                },
            ),
            (
                "MixedEntityTypes",
                Self::MixedEntityTypes {
                    group: "Basin".to_string(),
                    first_entity_id: 1,
                    first_entity_type: "inflow".to_string(),
                    entity_id: 4,
                    entity_type: "load".to_string(),
                },
            ),
        ]
    }
}

impl fmt::Display for CorrelationDiagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DiagonalNotOne {
                group,
                index,
                value,
                tolerance,
            } => write!(
                f,
                "CorrelationGroup '{group}': diagonal entry matrix[{index}][{index}] \
                 is {value}, expected 1.0 (±{tolerance}); \
                 correlation matrix diagonal must be 1.0"
            ),
            Self::OffDiagonalOutOfRange {
                group,
                row,
                column,
                value,
            } => write!(
                f,
                "CorrelationGroup '{group}': off-diagonal entry \
                 matrix[{row}][{column}] is {value}, outside valid range [-1.0, 1.0]; \
                 correlation coefficients must be in [-1.0, 1.0]"
            ),
            Self::NotSymmetric {
                group,
                row,
                column,
                value,
                mirrored_value,
                tolerance,
            } => write!(
                f,
                "CorrelationGroup '{group}': correlation matrix is not \
                 symmetric at ({row},{column}): matrix[{row}][{column}]={value} but \
                 matrix[{column}][{row}]={mirrored_value}; tolerance is {tolerance}"
            ),
            Self::MixedEntityTypes {
                group,
                first_entity_id,
                first_entity_type,
                entity_id,
                entity_type,
            } => write!(
                f,
                "CorrelationGroup '{group}': entity {first_entity_id} has type \
                 '{first_entity_type}' but entity {entity_id} has \
                 type '{entity_type}'; all entities in a group must share the same entity_type"
            ),
        }
    }
}

// ── Correlation matrix validation ─────────────────────────────────────────────

/// Validates correlation matrix symmetry, diagonal, and
/// off-diagonal range for all groups in all profiles of the correlation model.
///
/// Only runs when `data.correlation` is `Some`.
pub(super) fn check_correlation_matrices(data: &ParsedData, ctx: &mut ValidationContext) {
    let Some(correlation) = &data.correlation else {
        return;
    };

    for profile in correlation.profiles.values() {
        for group in &profile.groups {
            let n = group.entities.len();
            let group_name = &group.name;

            // The checks below require a square matrix; the matrix row count is guaranteed
            // to match entity count by Layer 4 (dimensional check 4). Be defensive.
            if group.matrix.len() != n {
                continue;
            }

            for i in 0..n {
                if group.matrix[i].len() != n {
                    continue;
                }
                for j in 0..n {
                    let val = group.matrix[i][j];

                    if i == j && (val - 1.0).abs() > CORR_TOLERANCE {
                        ctx.record_at(
                            "scenarios/correlation.json",
                            EntityLocator::CorrelationGroup {
                                name: group_name.clone(),
                                quoted: false,
                            },
                            CorrelationDiagnostic::DiagonalNotOne {
                                group: group_name.clone(),
                                index: i,
                                value: val,
                                tolerance: CORR_TOLERANCE,
                            },
                        );
                    }

                    if i != j && !((-1.0_f64)..=1.0).contains(&val) {
                        ctx.record_at(
                            "scenarios/correlation.json",
                            EntityLocator::CorrelationGroup {
                                name: group_name.clone(),
                                quoted: false,
                            },
                            CorrelationDiagnostic::OffDiagonalOutOfRange {
                                group: group_name.clone(),
                                row: i,
                                column: j,
                                value: val,
                            },
                        );
                    }

                    // Upper triangle only — avoids reporting each asymmetry twice.
                    if i < j {
                        let symmetric = group.matrix[j][i];
                        if (val - symmetric).abs() > CORR_TOLERANCE {
                            ctx.record_at(
                                "scenarios/correlation.json",
                                EntityLocator::CorrelationGroup {
                                    name: group_name.clone(),
                                    quoted: false,
                                },
                                CorrelationDiagnostic::NotSymmetric {
                                    group: group_name.clone(),
                                    row: i,
                                    column: j,
                                    value: val,
                                    mirrored_value: symmetric,
                                    tolerance: CORR_TOLERANCE,
                                },
                            );
                        }
                    }
                }
            }
        }
    }
}

// ── M4: Same-type enforcement within correlation groups ──────────────────────

/// Validates that all entities within each correlation group share the same
/// `entity_type` value. Mixed groups produce incorrect covariance matrices.
pub(super) fn check_correlation_same_type(data: &ParsedData, ctx: &mut ValidationContext) {
    let Some(correlation) = &data.correlation else {
        return;
    };

    for profile in correlation.profiles.values() {
        for group in &profile.groups {
            if group.entities.is_empty() {
                continue;
            }
            let first_type = &group.entities[0].entity_type;
            for entity in &group.entities[1..] {
                if entity.entity_type != *first_type {
                    ctx.record_at(
                        "scenarios/correlation.json",
                        EntityLocator::CorrelationGroup {
                            name: group.name.clone(),
                            quoted: true,
                        },
                        CorrelationDiagnostic::MixedEntityTypes {
                            group: group.name.clone(),
                            first_entity_id: group.entities[0].id.0,
                            first_entity_type: first_type.clone(),
                            entity_id: entity.id.0,
                            entity_type: entity.entity_type.clone(),
                        },
                    );
                    break;
                }
            }
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::panic,
    clippy::too_many_lines,
    clippy::doc_markdown,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
mod tests {
    use super::super::validate_semantic_stages_penalties_scenarios;
    use crate::test_support::*;

    use crate::validation::{ErrorKind, ValidationContext};

    // ── Correlation matrix symmetry ───────────────────────────────────────────

    /// Asymmetric matrix (matrix[0][1] != matrix[1][0]) produces a
    /// `BusinessRuleViolation` with "symmetric" in the message.
    #[test]
    fn test_5b_correlation_asymmetric() {
        let group = make_corr_group(
            "Asymmetric",
            vec![
                vec![1.0, 0.8],
                vec![0.5, 1.0], // asymmetric: should be 0.8
            ],
        );
        let corr = make_correlation(group);
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            make_stages_5b(vec![0]),
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            Some(corr),
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);
        assert!(ctx.has_errors());
        let errors = ctx.errors();
        let relevant: Vec<_> = errors
            .iter()
            .filter(|e| e.kind() == ErrorKind::BusinessRuleViolation)
            .collect();
        assert!(
            !relevant.is_empty(),
            "asymmetric matrix should produce BusinessRuleViolation"
        );
        let msg = &relevant[0].message();
        assert!(
            msg.contains("symmetric"),
            "message should contain 'symmetric', got: {msg}"
        );
    }

    // ── Correlation matrix diagonal ───────────────────────────────────────────

    /// Diagonal entry not equal to 1.0 produces a `BusinessRuleViolation`.
    #[test]
    fn test_5b_correlation_diagonal_not_one() {
        let group = make_corr_group(
            "BadDiag",
            vec![
                vec![0.9, 0.0], // diagonal entry 0.9 != 1.0
                vec![0.0, 1.0],
            ],
        );
        let corr = make_correlation(group);
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            make_stages_5b(vec![0]),
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            Some(corr),
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);
        assert!(ctx.has_errors());
        assert!(
            ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation),
            "diagonal != 1.0 should produce BusinessRuleViolation"
        );
    }

    // ── Correlation coefficient range ─────────────────────────────────────────

    /// Off-diagonal entry > 1.0 produces a `BusinessRuleViolation`.
    #[test]
    fn test_5b_correlation_off_diagonal_out_of_range() {
        let group = make_corr_group(
            "BadRange",
            vec![
                vec![1.0, 1.5], // 1.5 > 1.0 — out of range
                vec![1.5, 1.0],
            ],
        );
        let corr = make_correlation(group);
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            make_stages_5b(vec![0]),
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            Some(corr),
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);
        assert!(ctx.has_errors());
        assert!(
            ctx.errors()
                .iter()
                .any(|e| e.kind() == ErrorKind::BusinessRuleViolation),
            "off-diagonal > 1.0 should produce BusinessRuleViolation"
        );
    }

    // ── Correlation group entity-type coherence ───────────────────────────────

    /// A group mixing `inflow` and `load` entities produces exactly one
    /// `BusinessRuleViolation` error and no warning.
    #[test]
    fn test_5b_correlation_mixed_entity_types_rejected() {
        let mut group = make_corr_group("Mixed", vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        group.entities[1].entity_type = "load".to_string();
        let corr = make_correlation(group);
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            make_stages_5b(vec![0]),
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            Some(corr),
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);
        let errors = ctx.errors();
        let relevant: Vec<_> = errors
            .iter()
            .filter(|e| {
                e.kind() == ErrorKind::BusinessRuleViolation
                    && e.message().contains("must share the same entity_type")
            })
            .collect();
        assert_eq!(
            relevant.len(),
            1,
            "expected exactly one same-entity_type BusinessRuleViolation, got: {errors:?}"
        );
        assert!(
            !ctx.warnings()
                .iter()
                .any(|w| w.message().contains("entity_type")),
            "mixed entity types must not warn, got: {:?}",
            ctx.warnings()
        );
    }

    /// Valid symmetric correlation matrix produces no errors.
    #[test]
    fn test_5b_correlation_valid_symmetric() {
        let group = make_corr_group("Valid", vec![vec![1.0, 0.6], vec![0.6, 1.0]]);
        let corr = make_correlation(group);
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            make_stages_5b(vec![0]),
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            Some(corr),
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "valid symmetric matrix should produce no errors, got: {:?}",
            ctx.errors()
        );
    }

    // ── Edge case: no correlation data ────────────────────────────────────────

    /// `correlation = None` produces no false-positive errors.
    #[test]
    fn test_5b_no_correlation_no_inflow_no_false_positives() {
        let data = make_data_5b(
            vec![make_hydro_ordered_penalties(1)],
            make_stages_5b(vec![0]),
            vec![make_bus_with_deficit(1, 10.0)],
            vec![],
            vec![],
            None, // no correlation
        );
        let mut ctx = ValidationContext::new();
        validate_semantic_stages_penalties_scenarios(&data, &mut ctx);
        assert!(
            !ctx.has_errors(),
            "empty correlation and inflow should produce no errors, got: {:?}",
            ctx.errors()
        );
    }

    #[test]
    fn correlation_group_findings_carry_their_head_locator() {
        use crate::validation::referential::EntityLocator;

        let bad_diagonal = make_corr_group("BadDiag", vec![vec![0.9, 0.0], vec![0.0, 1.0]]);
        let mut mixed = make_corr_group("Mixed", vec![vec![1.0, 0.0], vec![0.0, 1.0]]);
        mixed.entities[1].entity_type = "load".to_string();

        let mut ctx = ValidationContext::new();
        for group in [bad_diagonal, mixed] {
            let data = make_data_5b(
                vec![make_hydro_ordered_penalties(1)],
                make_stages_5b(vec![0]),
                vec![make_bus_with_deficit(1, 10.0)],
                vec![],
                vec![],
                Some(make_correlation(group)),
            );
            validate_semantic_stages_penalties_scenarios(&data, &mut ctx);
        }
        let errors = ctx.errors();

        for (name, quoted, entity) in [
            ("BadDiag", false, "CorrelationGroup BadDiag"),
            ("Mixed", true, "CorrelationGroup 'Mixed'"),
        ] {
            let locator = EntityLocator::CorrelationGroup {
                name: name.to_string(),
                quoted,
            };
            assert_eq!(locator.to_string(), entity);
            assert!(
                errors
                    .iter()
                    .any(|e| e.locator() == Some(&locator) && e.entity.as_deref() == Some(entity)),
                "no finding carries {locator:?} with entity {entity:?}, got: {:?}",
                errors
                    .iter()
                    .map(|e| (&e.entity, e.locator()))
                    .collect::<Vec<_>>()
            );
        }
    }

    #[test]
    fn correlation_display_matches_the_pre_migration_text() {
        use super::CorrelationDiagnostic as D;

        let table: Vec<(D, &str, &str)> = vec![
            (
                D::DiagonalNotOne {
                    group: "Basin".to_string(),
                    index: 1,
                    value: 0.9,
                    tolerance: 1e-9,
                },
                "semantic.5b.15",
                "CorrelationGroup 'Basin': diagonal entry matrix[1][1] is 0.9, expected 1.0 (±0.000000001); correlation matrix diagonal must be 1.0",
            ),
            (
                D::OffDiagonalOutOfRange {
                    group: "Basin".to_string(),
                    row: 0,
                    column: 1,
                    value: 1.5,
                },
                "semantic.5b.16",
                "CorrelationGroup 'Basin': off-diagonal entry matrix[0][1] is 1.5, outside valid range [-1.0, 1.0]; correlation coefficients must be in [-1.0, 1.0]",
            ),
            (
                D::NotSymmetric {
                    group: "Basin".to_string(),
                    row: 0,
                    column: 1,
                    value: 0.8,
                    mirrored_value: 0.5,
                    tolerance: 1e-9,
                },
                "semantic.5b.14",
                "CorrelationGroup 'Basin': correlation matrix is not symmetric at (0,1): matrix[0][1]=0.8 but matrix[1][0]=0.5; tolerance is 0.000000001",
            ),
            (
                D::MixedEntityTypes {
                    group: "Basin".to_string(),
                    first_entity_id: 1,
                    first_entity_type: "inflow".to_string(),
                    entity_id: 4,
                    entity_type: "load".to_string(),
                },
                "semantic.5b.16a",
                "CorrelationGroup 'Basin': entity 1 has type 'inflow' but entity 4 has type 'load'; all entities in a group must share the same entity_type",
            ),
        ];

        for (diagnostic, id, text) in &table {
            assert_eq!(diagnostic.rule().id, *id, "{diagnostic:?}");
            assert_eq!(&diagnostic.to_string(), text, "{diagnostic:?}");
        }
        for (name, sample) in D::samples() {
            assert!(
                table.iter().any(|(diagnostic, _, _)| *diagnostic == sample),
                "sample {name} has no row in the oracle table"
            );
        }
    }
}
