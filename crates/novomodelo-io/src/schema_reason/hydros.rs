//! Reasons `system/hydros.json` fails the schema check.

use std::fmt;

#[cfg(any(test, feature = "test-support"))]
use novomodelo_core::EntityId;
use novomodelo_core::EntityLabel;

/// A schema failure of `hydros.json`; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum HydrosReason {
    /// A plant declares no `unit_groups`.
    UnitGroupsRequired,
    /// A bound or cost that must be at least zero.
    MustBeAtLeastZero {
        /// JSON key.
        name: &'static str,
        /// The declared value.
        value: f64,
    },
    /// `min_storage_hm3` above `max_storage_hm3`.
    StorageBoundsInverted {
        /// The declared `min_storage_hm3`.
        min: f64,
        /// The declared `max_storage_hm3`.
        max: f64,
    },
    /// A factor that must be finite and at least zero.
    MustBeFiniteAtLeastZero {
        /// JSON key.
        name: &'static str,
        /// The declared value.
        value: f64,
    },
    /// A plant repeated within one influence list.
    InfluenceListedTwice {
        /// The repeated plant, cited by the name the file gives it.
        hydro: EntityLabel,
        /// The influence list that repeats it.
        list: &'static str,
    },
    /// A plant listed in its own `outflow_influences`.
    InfluenceListsItself,
    /// An evaporation array that does not hold twelve elements.
    EvaporationArrayLength {
        /// The evaporation key.
        array: &'static str,
        /// The declared length.
        len: usize,
    },
    /// A `reference_volumes_hm3` element that is `NaN` or infinite.
    ReferenceVolumeNotFinite {
        /// The 0-based month.
        month: usize,
        /// The declared volume.
        value: f64,
    },
    /// A `reference_volumes_hm3` element below `min_storage_hm3`.
    ReferenceVolumeBelowMin {
        /// The 0-based month.
        month: usize,
        /// The declared volume.
        value: f64,
        /// The plant's `min_storage_hm3`.
        min_storage: f64,
    },
    /// A `reference_volumes_hm3` element above `max_storage_hm3`.
    ReferenceVolumeAboveMax {
        /// The 0-based month.
        month: usize,
        /// The declared volume.
        value: f64,
        /// The plant's `max_storage_hm3`.
        max_storage: f64,
    },
}

impl fmt::Display for HydrosReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnitGroupsRequired => f.write_str(
                "unit_groups is required: declare at least one group with id, name, bus_id, \
                 min/max_generation_mw and min/max_turbined_m3s",
            ),
            Self::MustBeAtLeastZero { name, value } => {
                write!(f, "{name} must be >= 0, got {value}")
            }
            Self::StorageBoundsInverted { min, max } => {
                write!(
                    f,
                    "min_storage_hm3 ({min}) must be <= max_storage_hm3 ({max})"
                )
            }
            Self::MustBeFiniteAtLeastZero { name, value } => {
                write!(f, "{name} must be finite and >= 0, got {value}")
            }
            Self::InfluenceListedTwice { hydro, list } => {
                write!(f, "{hydro} is listed more than once in {list}")
            }
            Self::InfluenceListsItself => f.write_str(
                "the hydro lists itself in outflow_influences; a hydro's own outflow is \
                 set by own_outflow_factor, not by listing itself",
            ),
            Self::EvaporationArrayLength { array, len } => write!(
                f,
                "evaporation {array} must have exactly 12 elements (one per calendar month), \
                 got {len}"
            ),
            Self::ReferenceVolumeNotFinite { month, value } => write!(
                f,
                "evaporation reference_volumes_hm3[{month}] must be finite, got {value}"
            ),
            Self::ReferenceVolumeBelowMin {
                month,
                value,
                min_storage,
            } => write!(
                f,
                "evaporation reference_volumes_hm3[{month}] ({value}) must be >= min_storage_hm3 \
                 ({min_storage})"
            ),
            Self::ReferenceVolumeAboveMax {
                month,
                value,
                max_storage,
            } => write!(
                f,
                "evaporation reference_volumes_hm3[{month}] ({value}) must be <= max_storage_hm3 \
                 ({max_storage})"
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl HydrosReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            ("UnitGroupsRequired", Self::UnitGroupsRequired),
            (
                "MustBeAtLeastZero",
                Self::MustBeAtLeastZero {
                    name: "min_storage_hm3",
                    value: -1.5,
                },
            ),
            (
                "StorageBoundsInverted",
                Self::StorageBoundsInverted {
                    min: 200.0,
                    max: 100.0,
                },
            ),
            (
                "MustBeFiniteAtLeastZero",
                Self::MustBeFiniteAtLeastZero {
                    name: "own_outflow_factor",
                    value: f64::NAN,
                },
            ),
            (
                "InfluenceListedTwice",
                Self::InfluenceListedTwice {
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    list: "outflow_influences",
                },
            ),
            ("InfluenceListsItself", Self::InfluenceListsItself),
            (
                "EvaporationArrayLength",
                Self::EvaporationArrayLength {
                    array: "coefficients_mm",
                    len: 11,
                },
            ),
            (
                "ReferenceVolumeNotFinite",
                Self::ReferenceVolumeNotFinite {
                    month: 4,
                    value: f64::INFINITY,
                },
            ),
            (
                "ReferenceVolumeBelowMin",
                Self::ReferenceVolumeBelowMin {
                    month: 0,
                    value: 5.0,
                    min_storage: 10.0,
                },
            ),
            (
                "ReferenceVolumeAboveMax",
                Self::ReferenceVolumeAboveMax {
                    month: 11,
                    value: 150.5,
                    max_storage: 100.0,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::HydrosReason;
    use super::HydrosReason::{
        EvaporationArrayLength, InfluenceListedTwice, InfluenceListsItself, MustBeAtLeastZero,
        MustBeFiniteAtLeastZero, ReferenceVolumeAboveMax, ReferenceVolumeBelowMin,
        ReferenceVolumeNotFinite, StorageBoundsInverted, UnitGroupsRequired,
    };
    use novomodelo_core::entity_label::EntityKind;
    use novomodelo_core::{EntityId, EntityLabel};

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(HydrosReason, &str); 10] = [
            (
                UnitGroupsRequired,
                "unit_groups is required: declare at least one group with id, name, bus_id, \
                 min/max_generation_mw and min/max_turbined_m3s",
            ),
            (
                MustBeAtLeastZero {
                    name: "min_storage_hm3",
                    value: -1.5,
                },
                "min_storage_hm3 must be >= 0, got -1.5",
            ),
            (
                StorageBoundsInverted {
                    min: 200.0,
                    max: 100.0,
                },
                "min_storage_hm3 (200) must be <= max_storage_hm3 (100)",
            ),
            (
                MustBeFiniteAtLeastZero {
                    name: "own_outflow_factor",
                    value: f64::NAN,
                },
                "own_outflow_factor must be finite and >= 0, got NaN",
            ),
            (
                InfluenceListedTwice {
                    hydro: EntityLabel::hydro("LAJES", EntityId(3)),
                    list: "outflow_influences",
                },
                "Hydro \"LAJES\" (id=3) is listed more than once in outflow_influences",
            ),
            (
                InfluenceListsItself,
                "the hydro lists itself in outflow_influences; a hydro's own outflow is set by \
                 own_outflow_factor, not by listing itself",
            ),
            (
                EvaporationArrayLength {
                    array: "coefficients_mm",
                    len: 11,
                },
                "evaporation coefficients_mm must have exactly 12 elements (one per calendar \
                 month), got 11",
            ),
            (
                ReferenceVolumeNotFinite {
                    month: 4,
                    value: f64::INFINITY,
                },
                "evaporation reference_volumes_hm3[4] must be finite, got inf",
            ),
            (
                ReferenceVolumeBelowMin {
                    month: 0,
                    value: 5.0,
                    min_storage: 10.0,
                },
                "evaporation reference_volumes_hm3[0] (5) must be >= min_storage_hm3 (10)",
            ),
            (
                ReferenceVolumeAboveMax {
                    month: 11,
                    value: 150.5,
                    max_storage: 100.0,
                },
                "evaporation reference_volumes_hm3[11] (150.5) must be <= max_storage_hm3 (100)",
            ),
        ];
        assert_eq!(table.len(), HydrosReason::samples().len());
        for (reason, expected) in table {
            assert_eq!(reason.to_string(), expected);
        }

        assert_eq!(
            EvaporationArrayLength {
                array: "reference_volumes_hm3",
                len: 13,
            }
            .to_string(),
            "evaporation reference_volumes_hm3 must have exactly 12 elements (one per calendar \
             month), got 13"
        );
        assert_eq!(
            InfluenceListedTwice {
                hydro: EntityLabel::new(EntityKind::Hydro, None, EntityId(7)),
                list: "incremental_inflow_influences",
            }
            .to_string(),
            "Hydro (id=7) is listed more than once in incremental_inflow_influences"
        );
        assert_eq!(
            MustBeFiniteAtLeastZero {
                name: "factor",
                value: -0.25,
            }
            .to_string(),
            "factor must be finite and >= 0, got -0.25"
        );
    }
}
