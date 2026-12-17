//! Warnings a policy load raises while it still succeeds.

use std::fmt;

use novomodelo_core::EntityLabel;
use novomodelo_io::config::InflowResidualDistribution;

use crate::policy::policy_load::UnusedStoredBases;

/// A policy-load warning; `Display` is the English text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PolicyLoadWarning {
    /// A checkpoint or study without an entity manifest, so slot identity cannot be verified.
    ManifestUnverifiable {
        /// The checkpoint's slot count.
        source_slots: usize,
        /// The study's slot count.
        current_slots: usize,
    },
    /// A slot dormant in the checkpoint but active in the study; its cut is loaded.
    DormantSlotActivated {
        /// The slot's position in the manifest.
        index: usize,
        /// The study's `(entity_type, entity_id, subindex)`.
        slot: (u8, i32, u32),
    },
    /// Stored bases the load did not use.
    UnusedStoredBases(UnusedStoredBases),
}

impl fmt::Display for PolicyLoadWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ManifestUnverifiable {
                source_slots,
                current_slots,
            } => write!(
                f,
                "entity manifest absent (source slots: {source_slots}, current slots: \
                 {current_slots}); slot identity could not be verified, relying on \
                 state_dimension alone"
            ),
            Self::DormantSlotActivated {
                index,
                slot: (entity_type, entity_id, subindex),
            } => write!(
                f,
                "slot {index} (entity_type={entity_type}, entity_id={entity_id}, \
                 subindex={subindex}) was dormant in the source policy but is active in the \
                 current study; loading its cut"
            ),
            Self::UnusedStoredBases(unused) => fmt::Display::fmt(unused, f),
        }
    }
}

/// A `lognormal_3p` inflow-residual warning; `Display` is the English text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InflowResidualWarning {
    /// Hydros whose seasonal mean inflow is not positive, so their inflow can take the normal
    /// residual.
    NonpositiveSeasonalMeans {
        /// At most 10 hydros, in ascending id order.
        named: Vec<NonpositiveMeanHydro>,
        /// The hydros beyond the first 10.
        unnamed: usize,
    },
    /// `inflow_non_negativity.method = "none"`, so an inflow that takes the normal residual can
    /// be negative.
    NegativeInflowPossible,
}

/// One hydro whose seasonal mean inflow is not positive, and where.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NonpositiveMeanHydro {
    /// The hydro.
    pub hydro: EntityLabel,
    /// Inclusive ascending ranges of the season ids with a mean <= 0.
    pub seasons: Vec<(usize, usize)>,
    /// Inclusive ascending ranges of the ids of the stages without a season that have a mean <= 0.
    pub stages: Vec<(usize, usize)>,
}

impl fmt::Display for InflowResidualWarning {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let key = format!(
            "modeling.inflow_residual.distribution = \"{}\"",
            InflowResidualDistribution::Lognormal3p.as_str()
        );
        match self {
            Self::NonpositiveSeasonalMeans { named, unnamed } => {
                let mut items: Vec<String> = named.iter().map(hydro_text).collect();
                if *unnamed > 0 {
                    items.push(format!("and {unnamed} more"));
                }
                write!(
                    f,
                    "{key}: the seasonal mean inflow is <= 0 at {}; there the inflow takes the \
                     normal residual whenever its conditional mean is not positive",
                    items.join(", ")
                )
            }
            Self::NegativeInflowPossible => write!(
                f,
                "{key} with modeling.inflow_non_negativity.method = \"none\": an inflow that \
                 takes the normal residual can be negative"
            ),
        }
    }
}

fn hydro_text(item: &NonpositiveMeanHydro) -> String {
    let periods: Vec<String> = [("season", &item.seasons), ("stage", &item.stages)]
        .into_iter()
        .filter(|(_, ranges)| !ranges.is_empty())
        .map(|(kind, ranges)| {
            let plural = if matches!(ranges.as_slice(), [(start, end)] if start == end) {
                ""
            } else {
                "s"
            };
            format!("{kind}{plural} {}", ranges_text(ranges))
        })
        .collect();
    format!("{} ({})", item.hydro, periods.join("; "))
}

fn ranges_text(ranges: &[(usize, usize)]) -> String {
    ranges
        .iter()
        .map(|&(start, end)| {
            if start == end {
                start.to_string()
            } else {
                format!("{start}-{end}")
            }
        })
        .collect::<Vec<_>>()
        .join(", ")
}

#[cfg(any(test, feature = "test-support"))]
impl PolicyLoadWarning {
    /// One warning per variant, with one `UnusedStoredBases` per misfit, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use crate::policy::policy_load::StoredBasisMisfit;
        use crate::setup::NodeId;

        let unused = |first_reason| {
            Self::UnusedStoredBases(UnusedStoredBases {
                count: 3,
                total: 12,
                first_node: NodeId(4),
                first_reason,
            })
        };
        vec![
            (
                "ManifestUnverifiable",
                Self::ManifestUnverifiable {
                    source_slots: 0,
                    current_slots: 2,
                },
            ),
            (
                "DormantSlotActivated",
                Self::DormantSlotActivated {
                    index: 5,
                    slot: (2, 17, 1),
                },
            ),
            (
                "UnusedStoredBases::Columns",
                unused(StoredBasisMisfit::Columns {
                    expected: 40,
                    found: 38,
                }),
            ),
            (
                "UnusedStoredBases::Rows",
                unused(StoredBasisMisfit::Rows {
                    expected: 25,
                    found: 24,
                }),
            ),
            (
                "UnusedStoredBases::BasicCount",
                unused(StoredBasisMisfit::BasicCount {
                    expected: 25,
                    found: 26,
                }),
            ),
            (
                "UnusedStoredBases::UnmappedSlot",
                unused(StoredBasisMisfit::UnmappedSlot { slot: 9 }),
            ),
        ]
    }
}

#[cfg(any(test, feature = "test-support"))]
impl InflowResidualWarning {
    /// One warning per variant, plus the singular forms of `NonpositiveSeasonalMeans`.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        use novomodelo_core::EntityId;
        vec![
            (
                "NonpositiveSeasonalMeans",
                Self::NonpositiveSeasonalMeans {
                    named: vec![
                        NonpositiveMeanHydro {
                            hydro: EntityLabel::hydro("Furnas", EntityId(0)),
                            seasons: vec![(0, 2), (5, 5)],
                            stages: vec![(7, 7)],
                        },
                        NonpositiveMeanHydro {
                            hydro: EntityLabel::hydro("Sobradinho", EntityId(1)),
                            seasons: vec![(3, 3)],
                            stages: Vec::new(),
                        },
                    ],
                    unnamed: 2,
                },
            ),
            (
                "NonpositiveSeasonalMeans::Single",
                Self::NonpositiveSeasonalMeans {
                    named: vec![NonpositiveMeanHydro {
                        hydro: EntityLabel::hydro("Itaipu", EntityId(4)),
                        seasons: Vec::new(),
                        stages: vec![(2, 2)],
                    }],
                    unnamed: 0,
                },
            ),
            ("NegativeInflowPossible", Self::NegativeInflowPossible),
        ]
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::{InflowResidualWarning, PolicyLoadWarning};
    use crate::validation_reason::variant_names;

    const UNUSED_TAIL: &str = "); a stored basis is used only when its column count equals the \
         LP's, its row count equals the LP's template rows plus its recorded cut rows, its \
         basic count equals its row count, and every recorded cut-row slot holds a loaded cut; \
         the policy was trained on a different LP";

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, String); 6] = [
            (
                "ManifestUnverifiable",
                "entity manifest absent (source slots: 0, current slots: 2); slot identity could \
                 not be verified, relying on state_dimension alone"
                    .to_owned(),
            ),
            (
                "DormantSlotActivated",
                "slot 5 (entity_type=2, entity_id=17, subindex=1) was dormant in the source \
                 policy but is active in the current study; loading its cut"
                    .to_owned(),
            ),
            (
                "UnusedStoredBases::Columns",
                format!(
                    "stored bases not used: 3 of 12 do not fit the current LP (first: node 4, 38 \
                     columns, the LP has 40{UNUSED_TAIL}"
                ),
            ),
            (
                "UnusedStoredBases::Rows",
                format!(
                    "stored bases not used: 3 of 12 do not fit the current LP (first: node 4, 24 \
                     rows, the LP expects 25{UNUSED_TAIL}"
                ),
            ),
            (
                "UnusedStoredBases::BasicCount",
                format!(
                    "stored bases not used: 3 of 12 do not fit the current LP (first: node 4, 26 \
                     basic entries for 25 rows{UNUSED_TAIL}"
                ),
            ),
            (
                "UnusedStoredBases::UnmappedSlot",
                format!(
                    "stored bases not used: 3 of 12 do not fit the current LP (first: node 4, a \
                     cut row at slot 9, which holds no loaded cut{UNUSED_TAIL}"
                ),
            ),
        ];
        let samples = PolicyLoadWarning::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, warning), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(warning.to_string(), text, "{name}");
        }
    }

    #[test]
    fn every_policy_load_warning_variant_has_a_sample() {
        let sampled: BTreeSet<String> = PolicyLoadWarning::samples()
            .into_iter()
            .map(|(name, _)| name.split("::").next().unwrap_or(name).to_owned())
            .collect();
        let declared: BTreeSet<String> =
            variant_names(include_str!("warning.rs"), "PolicyLoadWarning")
                .into_iter()
                .collect();
        assert_eq!(declared, sampled);
    }

    #[test]
    fn inflow_residual_display_matches_the_pre_migration_text() {
        const KEY: &str = "modeling.inflow_residual.distribution = \"lognormal_3p\"";
        const TAIL: &str = "; there the inflow takes the normal residual whenever its conditional \
             mean is not positive";
        let expected: [(&str, String); 3] = [
            (
                "NonpositiveSeasonalMeans",
                format!(
                    "{KEY}: the seasonal mean inflow is <= 0 at Hydro \"Furnas\" (id=0) \
                     (seasons 0-2, 5; stage 7), Hydro \"Sobradinho\" (id=1) (season 3), and 2 \
                     more{TAIL}"
                ),
            ),
            (
                "NonpositiveSeasonalMeans::Single",
                format!(
                    "{KEY}: the seasonal mean inflow is <= 0 at Hydro \"Itaipu\" (id=4) (stage 2){TAIL}"
                ),
            ),
            (
                "NegativeInflowPossible",
                format!(
                    "{KEY} with modeling.inflow_non_negativity.method = \"none\": an inflow that \
                     takes the normal residual can be negative"
                ),
            ),
        ];
        let samples = InflowResidualWarning::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, warning), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(warning.to_string(), text, "{name}");
        }
    }

    #[test]
    fn every_inflow_residual_warning_variant_has_a_sample() {
        let sampled: BTreeSet<String> = InflowResidualWarning::samples()
            .into_iter()
            .map(|(name, _)| name.split("::").next().unwrap_or(name).to_owned())
            .collect();
        let declared: BTreeSet<String> =
            variant_names(include_str!("warning.rs"), "InflowResidualWarning")
                .into_iter()
                .collect();
        assert_eq!(declared, sampled);
    }
}
