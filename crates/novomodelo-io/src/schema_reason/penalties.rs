//! Reasons `penalties.json`, a penalty override and a `buses.json` deficit curve fail the schema check.

use std::fmt;

use novomodelo_core::entity_label::EntityKind;
use novomodelo_core::{EntityId, EntityLabel};

use crate::deficit_curve::DeficitCurveDefect;

/// How a penalty cost misses the range its field states; `Display` is the English text.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PenaltyDefect {
    /// A cost that is `NaN` or infinite.
    NotFinite {
        /// The declared value.
        value: f64,
    },
    /// A cost that must be at least zero.
    Negative {
        /// The declared value.
        value: f64,
    },
    /// A cost that must be strictly positive.
    NotPositive {
        /// The declared value.
        value: f64,
    },
}

impl fmt::Display for PenaltyDefect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotFinite { value } => write!(f, "penalty value must be finite, got {value}"),
            Self::Negative { value } => write!(f, "penalty value must be >= 0.0, got {value}"),
            Self::NotPositive { value } => write!(f, "penalty value must be > 0.0, got {value}"),
        }
    }
}

/// A schema failure of the penalty or bus files; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum PenaltiesReason {
    /// A penalty cost outside the range its field states.
    Penalty {
        /// How the cost misses its range.
        defect: PenaltyDefect,
    },
    /// A line's penalty cost outside its range, in `lines.json` or an override row.
    LinePenalty {
        /// The line id.
        line_id: i32,
        /// The stage of the override row; `None` in `lines.json`.
        stage_id: Option<i32>,
        /// How the cost misses its range.
        defect: PenaltyDefect,
    },
    /// A non-controllable source's penalty cost outside its range, in its entity file or an
    /// override row.
    NcsPenalty {
        /// The source id.
        source_id: i32,
        /// The stage of the override row; `None` in the entity file.
        stage_id: Option<i32>,
        /// How the cost misses its range.
        defect: PenaltyDefect,
    },
    /// A bus or hydro override row's penalty cost outside its range.
    StagePenalty {
        /// Whether the row is about a bus or a hydro.
        kind: EntityKind,
        /// The bus or hydro id.
        id: EntityId,
        /// The stage of the row.
        stage_id: i32,
        /// How the cost misses its range.
        defect: PenaltyDefect,
    },
    /// A deficit-segment curve that breaks one of its rules.
    DeficitCurve {
        /// The broken rule.
        defect: DeficitCurveDefect,
    },
}

impl fmt::Display for PenaltiesReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Penalty { defect } => fmt::Display::fmt(defect, f),
            Self::LinePenalty {
                line_id,
                stage_id,
                defect,
            } => write_owned(f, defect, "line", *line_id, *stage_id),
            Self::NcsPenalty {
                source_id,
                stage_id,
                defect,
            } => write_owned(f, defect, "ncs", *source_id, *stage_id),
            Self::StagePenalty {
                kind,
                id,
                stage_id,
                defect,
            } => write!(
                f,
                "{}, stage {stage_id}: {defect}",
                EntityLabel::new(*kind, None, *id)
            ),
            Self::DeficitCurve { defect } => fmt::Display::fmt(defect, f),
        }
    }
}

fn write_owned(
    f: &mut fmt::Formatter<'_>,
    defect: &PenaltyDefect,
    kind: &str,
    id: i32,
    stage_id: Option<i32>,
) -> fmt::Result {
    match stage_id {
        None => write!(f, "{defect} ({kind} {id})"),
        Some(stage) => write!(f, "{defect} ({kind} {id}, stage {stage})"),
    }
}

#[cfg(any(test, feature = "test-support"))]
impl PenaltiesReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "Penalty",
                Self::Penalty {
                    defect: PenaltyDefect::NotPositive { value: 0.0 },
                },
            ),
            (
                "LinePenalty",
                Self::LinePenalty {
                    line_id: 7,
                    stage_id: Some(4),
                    defect: PenaltyDefect::NotPositive { value: 0.0 },
                },
            ),
            (
                "NcsPenalty",
                Self::NcsPenalty {
                    source_id: 3,
                    stage_id: None,
                    defect: PenaltyDefect::Negative { value: -1.5 },
                },
            ),
            (
                "StagePenalty",
                Self::StagePenalty {
                    kind: EntityKind::Hydro,
                    id: EntityId(124),
                    stage_id: 4,
                    defect: PenaltyDefect::NotFinite { value: f64::NAN },
                },
            ),
            (
                "DeficitCurve",
                Self::DeficitCurve {
                    defect: DeficitCurveDefect::DepthNegative { depth: -5.0 },
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::PenaltiesReason::{DeficitCurve, LinePenalty, NcsPenalty, Penalty, StagePenalty};
    use super::{PenaltiesReason, PenaltyDefect};
    use crate::deficit_curve::DeficitCurveDefect;
    use novomodelo_core::EntityId;
    use novomodelo_core::entity_label::EntityKind;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(PenaltiesReason, &str); 5] = [
            (
                Penalty {
                    defect: PenaltyDefect::NotPositive { value: 0.0 },
                },
                "penalty value must be > 0.0, got 0",
            ),
            (
                LinePenalty {
                    line_id: 7,
                    stage_id: Some(4),
                    defect: PenaltyDefect::NotPositive { value: 0.0 },
                },
                "penalty value must be > 0.0, got 0 (line 7, stage 4)",
            ),
            (
                NcsPenalty {
                    source_id: 3,
                    stage_id: None,
                    defect: PenaltyDefect::Negative { value: -1.5 },
                },
                "penalty value must be >= 0.0, got -1.5 (ncs 3)",
            ),
            (
                StagePenalty {
                    kind: EntityKind::Hydro,
                    id: EntityId(124),
                    stage_id: 4,
                    defect: PenaltyDefect::NotFinite { value: f64::NAN },
                },
                "Hydro (id=124), stage 4: penalty value must be finite, got NaN",
            ),
            (
                DeficitCurve {
                    defect: DeficitCurveDefect::DepthNegative { depth: -5.0 },
                },
                "depth_mw must be >= 0.0, got -5",
            ),
        ];
        assert_eq!(table.len(), PenaltiesReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }
    }
}
