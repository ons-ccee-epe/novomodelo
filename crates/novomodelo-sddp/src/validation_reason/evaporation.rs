//! Reasons the evaporation model builder refuses a linearization.

use std::fmt;

/// An evaporation-model failure; `Display` is the English text.
#[derive(Debug, Clone, PartialEq)]
pub enum EvaporationReason {
    /// A linearized evaporation whose volume slope is not finite.
    SlopeNotFinite {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The stage whose coefficient is not finite.
        stage: i32,
        /// The computed volume slope.
        volume_slope_m3s_per_hm3: f64,
    },
    /// A linearized evaporation whose intercept is not finite.
    InterceptNotFinite {
        /// The hydro's name.
        hydro_name: String,
        /// The hydro's id.
        hydro_id: i32,
        /// The stage whose coefficient is not finite.
        stage: i32,
        /// The computed intercept.
        intercept_m3s: f64,
    },
}

impl fmt::Display for EvaporationReason {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SlopeNotFinite {
                hydro_name,
                hydro_id,
                stage,
                volume_slope_m3s_per_hm3,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) stage {stage}: computed \
                 volume_slope_m3s_per_hm3 = {volume_slope_m3s_per_hm3} is not finite. Check \
                 geometry data for degenerate area-volume curve points."
            ),
            Self::InterceptNotFinite {
                hydro_name,
                hydro_id,
                stage,
                intercept_m3s,
            } => write!(
                f,
                "hydro {hydro_name} (id={hydro_id}) stage {stage}: computed intercept_m3s = \
                 {intercept_m3s} is not finite. Check geometry data for degenerate area-volume \
                 curve points."
            ),
        }
    }
}

#[cfg(any(test, feature = "test-support"))]
impl EvaporationReason {
    /// One reason per variant, named by the variant.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![
            (
                "SlopeNotFinite",
                Self::SlopeNotFinite {
                    hydro_name: "Furnas".to_owned(),
                    hydro_id: 3,
                    stage: 5,
                    volume_slope_m3s_per_hm3: f64::INFINITY,
                },
            ),
            (
                "InterceptNotFinite",
                Self::InterceptNotFinite {
                    hydro_name: "Furnas".to_owned(),
                    hydro_id: 3,
                    stage: 5,
                    intercept_m3s: f64::NAN,
                },
            ),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::EvaporationReason;

    #[test]
    fn display_matches_the_pre_migration_text() {
        let expected: [(&str, &str); 2] = [
            (
                "SlopeNotFinite",
                "hydro Furnas (id=3) stage 5: computed volume_slope_m3s_per_hm3 = \
                 inf is not finite. Check geometry data for \
                 degenerate area-volume curve points.",
            ),
            (
                "InterceptNotFinite",
                "hydro Furnas (id=3) stage 5: computed intercept_m3s = NaN is not \
                 finite. Check geometry data for degenerate area-volume curve points.",
            ),
        ];
        let samples = EvaporationReason::samples();
        assert_eq!(expected.len(), samples.len());
        for ((name, reason), (expected_name, text)) in samples.iter().zip(expected) {
            assert_eq!(*name, expected_name);
            assert_eq!(reason.to_string(), text, "{name}");
        }
    }
}
