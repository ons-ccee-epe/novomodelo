//! Reasons the boundary reconciler refuses to rebind a slot.

use std::fmt;

use novomodelo_core::EntityLabel;

/// A boundary rebind refusal; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum ReconcileReason {
    /// A live source forward-family slot whose `interval_start` does not decode.
    SourceIntervalStartUndecodable {
        /// The slot's entity id.
        entity_id: i32,
        /// The slot's subindex.
        subindex: u32,
        /// The raw `interval_start` stamp.
        interval_start: i32,
    },
    /// A live source forward-family slot whose `interval_end` does not decode.
    SourceIntervalEndUndecodable {
        /// The slot's entity id.
        entity_id: i32,
        /// The slot's subindex.
        subindex: u32,
        /// The raw `interval_end` stamp.
        interval_end: i32,
    },
    /// A live source forward-family slot whose interval spans no time.
    SourceIntervalNonPositive {
        /// The slot's entity id.
        entity_id: i32,
        /// The slot's subindex.
        subindex: u32,
        /// The raw `interval_start` stamp.
        interval_start: i32,
        /// The raw `interval_end` stamp.
        interval_end: i32,
    },
    /// A target hydro storage slot the boundary policy does not price.
    StoragePlantNotPriced {
        /// The hydro.
        hydro: EntityLabel,
    },
    /// A target inflow-lag slot the boundary policy has no coefficient for.
    LagCoefficientMissing {
        /// The hydro.
        hydro: EntityLabel,
        /// The lag depth of the slot.
        depth: u32,
    },
    /// An inflow-lag slot whose reference date differs between boundary and study.
    LagReferenceDateDiffers {
        /// The hydro.
        hydro: EntityLabel,
        /// The lag depth of the slot.
        depth: u32,
        /// The boundary policy's reference date, rendered.
        boundary: String,
        /// The current study's reference date, rendered.
        current: String,
    },
    /// A live target forward-family slot whose `interval_start` does not decode.
    TargetIntervalStartUndecodable {
        /// The slot's entity id.
        entity_id: i32,
        /// The slot's subindex.
        subindex: u32,
        /// The raw `interval_start` stamp.
        interval_start: i32,
    },
    /// A live target forward-family slot whose `interval_end` does not decode.
    TargetIntervalEndUndecodable {
        /// The slot's entity id.
        entity_id: i32,
        /// The slot's subindex.
        subindex: u32,
        /// The raw `interval_end` stamp.
        interval_end: i32,
    },
}

impl fmt::Display for ReconcileReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SourceIntervalStartUndecodable {
                entity_id,
                subindex,
                interval_start,
            } => write!(
                f,
                "boundary policy source forward-family slot (entity_id={entity_id}, \
                 subindex={subindex}) has an undecodable interval_start {interval_start}"
            ),
            Self::SourceIntervalEndUndecodable {
                entity_id,
                subindex,
                interval_end,
            } => write!(
                f,
                "boundary policy source forward-family slot (entity_id={entity_id}, \
                 subindex={subindex}) has an undecodable interval_end {interval_end}"
            ),
            Self::SourceIntervalNonPositive {
                entity_id,
                subindex,
                interval_start,
                interval_end,
            } => write!(
                f,
                "boundary policy source forward-family slot (entity_id={entity_id}, \
                 subindex={subindex}) has a non-positive delivery interval: \
                 interval_start={interval_start}, interval_end={interval_end}"
            ),
            Self::StoragePlantNotPriced { hydro } => write!(
                f,
                "boundary policy does not price {hydro}; it was trained on a different set of \
                 plants"
            ),
            Self::LagCoefficientMissing { hydro, depth } => write!(
                f,
                "boundary policy has no inflow-lag coefficient for {hydro} at lag depth {depth}: \
                 the boundary is lag-depth-incompatible with the current study"
            ),
            Self::LagReferenceDateDiffers {
                hydro,
                depth,
                boundary,
                current,
            } => write!(
                f,
                "boundary policy's inflow-lag coefficient for {hydro} at lag depth {depth} \
                 references a different past than the current study: boundary {boundary}, \
                 current {current}"
            ),
            Self::TargetIntervalStartUndecodable {
                entity_id,
                subindex,
                interval_start,
            } => write!(
                f,
                "boundary policy target forward-family slot (entity_id={entity_id}, \
                 subindex={subindex}) has an undecodable interval_start {interval_start}"
            ),
            Self::TargetIntervalEndUndecodable {
                entity_id,
                subindex,
                interval_end,
            } => write!(
                f,
                "boundary policy target forward-family slot (entity_id={entity_id}, \
                 subindex={subindex}) has an undecodable interval_end {interval_end}"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl ReconcileReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use novomodelo_core::EntityId;
        let hydro = || EntityLabel::hydro("Furnas", EntityId(7));
        vec![
            (
                "SourceIntervalStartUndecodable",
                Self::SourceIntervalStartUndecodable {
                    entity_id: 3,
                    subindex: 2,
                    interval_start: 20_251_399,
                },
            ),
            (
                "SourceIntervalEndUndecodable",
                Self::SourceIntervalEndUndecodable {
                    entity_id: 3,
                    subindex: 2,
                    interval_end: 20_250_231,
                },
            ),
            (
                "SourceIntervalNonPositive",
                Self::SourceIntervalNonPositive {
                    entity_id: 3,
                    subindex: 2,
                    interval_start: 20_250_201,
                    interval_end: 20_250_101,
                },
            ),
            (
                "StoragePlantNotPriced",
                Self::StoragePlantNotPriced { hydro: hydro() },
            ),
            (
                "LagCoefficientMissing",
                Self::LagCoefficientMissing {
                    hydro: hydro(),
                    depth: 4,
                },
            ),
            (
                "LagReferenceDateDiffers",
                Self::LagReferenceDateDiffers {
                    hydro: hydro(),
                    depth: 4,
                    boundary: "2024-12-01".to_owned(),
                    current: "2025-01-01".to_owned(),
                },
            ),
            (
                "TargetIntervalStartUndecodable",
                Self::TargetIntervalStartUndecodable {
                    entity_id: 3,
                    subindex: 2,
                    interval_start: 20_251_399,
                },
            ),
            (
                "TargetIntervalEndUndecodable",
                Self::TargetIntervalEndUndecodable {
                    entity_id: 3,
                    subindex: 2,
                    interval_end: 20_250_231,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::ReconcileReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 8] = [
            (
                "SourceIntervalStartUndecodable",
                "boundary policy source forward-family slot (entity_id=3, subindex=2) has an \
                 undecodable interval_start 20251399",
            ),
            (
                "SourceIntervalEndUndecodable",
                "boundary policy source forward-family slot (entity_id=3, subindex=2) has an \
                 undecodable interval_end 20250231",
            ),
            (
                "SourceIntervalNonPositive",
                "boundary policy source forward-family slot (entity_id=3, subindex=2) has a \
                 non-positive delivery interval: interval_start=20250201, interval_end=20250101",
            ),
            (
                "StoragePlantNotPriced",
                "boundary policy does not price Hydro \"Furnas\" (id=7); it was trained on a \
                 different set of plants",
            ),
            (
                "LagCoefficientMissing",
                "boundary policy has no inflow-lag coefficient for Hydro \"Furnas\" (id=7) at lag \
                 depth 4: the boundary is lag-depth-incompatible with the current study",
            ),
            (
                "LagReferenceDateDiffers",
                "boundary policy's inflow-lag coefficient for Hydro \"Furnas\" (id=7) at lag depth \
                 4 references a different past than the current study: boundary 2024-12-01, \
                 current 2025-01-01",
            ),
            (
                "TargetIntervalStartUndecodable",
                "boundary policy target forward-family slot (entity_id=3, subindex=2) has an \
                 undecodable interval_start 20251399",
            ),
            (
                "TargetIntervalEndUndecodable",
                "boundary policy target forward-family slot (entity_id=3, subindex=2) has an \
                 undecodable interval_end 20250231",
            ),
        ];
        let samples = ReconcileReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
