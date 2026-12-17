//! Single owner of the range each penalty cost must lie in.

use novomodelo_core::{EntityId, entity_label::EntityKind};

use crate::schema_reason::penalties::{PenaltiesReason, PenaltyDefect};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PenaltyRange {
    NonNegative,
    Positive,
}

impl PenaltyRange {
    pub(crate) fn of(key: &str) -> Self {
        match key {
            "turbined_cost" | "diversion_cost" | "spillage_cost" | "curtailment_cost" => {
                Self::NonNegative
            }
            _ => Self::Positive,
        }
    }

    pub(crate) fn check(self, value: f64) -> Result<(), PenaltyDefect> {
        if !value.is_finite() {
            return Err(PenaltyDefect::NotFinite { value });
        }
        match self {
            Self::NonNegative if value < 0.0 => Err(PenaltyDefect::Negative { value }),
            Self::Positive if value <= 0.0 => Err(PenaltyDefect::NotPositive { value }),
            _ => Ok(()),
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum OwnerKind {
    Line,
    Ncs,
}

/// The line or non-controllable source a refused cost belongs to.
#[derive(Clone, Copy)]
pub(crate) struct PenaltyOwner {
    kind: OwnerKind,
    id: EntityId,
    stage: Option<i32>,
}

impl PenaltyOwner {
    pub(crate) fn entity(kind: OwnerKind, id: EntityId) -> Self {
        Self {
            kind,
            id,
            stage: None,
        }
    }

    pub(crate) fn stage_row(kind: OwnerKind, id: EntityId, stage: i32) -> Self {
        Self {
            kind,
            id,
            stage: Some(stage),
        }
    }

    pub(crate) fn check(self, key: &str, value: f64) -> Result<(), PenaltiesReason> {
        PenaltyRange::of(key)
            .check(value)
            .map_err(|defect| match self.kind {
                OwnerKind::Line => PenaltiesReason::LinePenalty {
                    line_id: self.id.0,
                    stage_id: self.stage,
                    defect,
                },
                OwnerKind::Ncs => PenaltiesReason::NcsPenalty {
                    source_id: self.id.0,
                    stage_id: self.stage,
                    defect,
                },
            })
    }
}

pub(crate) fn check_stage_row(
    kind: EntityKind,
    id: EntityId,
    stage: i32,
    key: &str,
    value: f64,
) -> Result<(), PenaltiesReason> {
    PenaltyRange::of(key)
        .check(value)
        .map_err(|defect| PenaltiesReason::StagePenalty {
            kind,
            id,
            stage_id: stage,
            defect,
        })
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::{OwnerKind, PenaltyOwner, PenaltyRange, check_stage_row};
    use crate::schema_reason::penalties::PenaltyDefect;
    use crate::test_support::PENALTY_RANGE_ORACLE;
    use novomodelo_core::{EntityId, entity_label::EntityKind};

    const BOTH: [PenaltyRange; 2] = [PenaltyRange::NonNegative, PenaltyRange::Positive];

    #[test]
    fn check_refuses_non_finite_values_first() {
        for range in BOTH {
            for value in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let defect = range.check(value).unwrap_err();
                assert!(
                    matches!(defect, PenaltyDefect::NotFinite { .. }),
                    "{range:?} {value}: got {defect:?}"
                );
            }
        }
    }

    #[test]
    fn non_negative_accepts_zero_and_refuses_negatives() {
        for value in [-1.0, -f64::MIN_POSITIVE] {
            let defect = PenaltyRange::NonNegative.check(value).unwrap_err();
            assert_eq!(defect, PenaltyDefect::Negative { value });
        }
        for value in [-0.0, 0.0, f64::from_bits(1), 1.0, f64::MAX] {
            assert_eq!(PenaltyRange::NonNegative.check(value), Ok(()), "{value}");
        }
    }

    #[test]
    fn positive_refuses_zero_and_negatives() {
        for value in [-1.0, -f64::MIN_POSITIVE, -0.0, 0.0] {
            let defect = PenaltyRange::Positive.check(value).unwrap_err();
            assert_eq!(defect, PenaltyDefect::NotPositive { value });
        }
        for value in [f64::from_bits(1), 1.0, f64::MAX] {
            assert_eq!(PenaltyRange::Positive.check(value), Ok(()), "{value}");
        }
    }

    #[test]
    fn of_matches_the_independent_oracle() {
        for (key, zero_ok) in PENALTY_RANGE_ORACLE {
            let expected = if zero_ok {
                PenaltyRange::NonNegative
            } else {
                PenaltyRange::Positive
            };
            assert_eq!(PenaltyRange::of(key), expected, "{key}");
        }
    }

    #[test]
    fn messages_are_the_shared_bodies() {
        let body = |range: PenaltyRange, value: f64| range.check(value).unwrap_err().to_string();
        assert_eq!(
            body(PenaltyRange::Positive, 0.0),
            "penalty value must be > 0.0, got 0"
        );
        assert_eq!(
            body(PenaltyRange::NonNegative, -1.0),
            "penalty value must be >= 0.0, got -1"
        );
        assert_eq!(
            body(PenaltyRange::Positive, f64::NAN),
            "penalty value must be finite, got NaN"
        );
    }

    #[test]
    fn owner_appends_the_entity() {
        let message = |result: Result<(), crate::schema_reason::penalties::PenaltiesReason>| {
            result.unwrap_err().to_string()
        };
        let line = PenaltyOwner::entity(OwnerKind::Line, EntityId(7));
        assert_eq!(
            message(line.check("exchange_cost", 0.0)),
            "penalty value must be > 0.0, got 0 (line 7)"
        );
        let ncs_row = PenaltyOwner::stage_row(OwnerKind::Ncs, EntityId(3), 4);
        assert_eq!(
            message(ncs_row.check("curtailment_cost", -1.0)),
            "penalty value must be >= 0.0, got -1 (ncs 3, stage 4)"
        );
        assert_eq!(ncs_row.check("curtailment_cost", 0.0), Ok(()));
    }

    #[test]
    fn stage_row_cites_the_entity_by_id_and_the_stage() {
        assert_eq!(
            check_stage_row(
                EntityKind::Hydro,
                EntityId(5),
                4,
                "fpha_violation_cost",
                0.0
            )
            .unwrap_err()
            .to_string(),
            "Hydro (id=5), stage 4: penalty value must be > 0.0, got 0"
        );
    }
}
