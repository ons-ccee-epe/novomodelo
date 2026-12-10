//! Inflow non-negativity treatment method for SDDP subproblems.
//!
//! [`InflowNonNegativityMethod`] is a flat enum of the strategies for handling
//! negative PAR(p) inflow realisations, dispatched via `match` when constructing
//! LP templates and extracting simulation results.

use novomodelo_io::config::InflowNonNegativityConfig;
use novomodelo_io::config::InflowNonNegativityMethod::Penalty;
use novomodelo_io::config::InflowNonNegativityMethod::Truncation;
use novomodelo_io::config::InflowNonNegativityMethod::TruncationWithPenalty;
/// Inflow non-negativity treatment method.
///
/// The variant must be the same across all stages (set once at solver
/// initialisation from the loaded case config). Under either truncation method
/// the lower bound is not guaranteed to stay below the upper bound, and a `gap`
/// stopping rule can report convergence that has not occurred (Larroyd et al.
/// (2022), the paper's §2.5).
///
/// # Examples
///
/// ```rust
/// use novomodelo_sddp::InflowNonNegativityMethod;
///
/// let penalty = InflowNonNegativityMethod::Penalty;
/// assert!(penalty.has_slack_columns());
///
/// let none = InflowNonNegativityMethod::None;
/// assert!(!none.has_slack_columns());
///
/// assert!(InflowNonNegativityMethod::Truncation.has_slack_columns());
/// ```
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
pub enum InflowNonNegativityMethod {
    /// No slack column; a negative inflow realisation can make the LP infeasible.
    None,

    /// The PAR value `r` stays raw; the slack is fixed per solve at the truncation
    /// amount `max(−r, 0)`, at cost 0.
    Truncation,

    /// Slack `[0, ∞)` priced at `inflow_nonnegativity_cost` times the stage hours.
    Penalty,

    /// The PAR value `r` stays raw; the slack is capped per solve at the truncation
    /// amount `max(−r, 0)` and priced like `Penalty`.
    TruncationWithPenalty,
}

impl InflowNonNegativityMethod {
    /// Returns `true` when slack columns are appended to the LP.
    ///
    /// # Examples
    ///
    /// ```rust
    /// use novomodelo_sddp::InflowNonNegativityMethod;
    ///
    /// assert!(!InflowNonNegativityMethod::None.has_slack_columns());
    /// assert!(InflowNonNegativityMethod::Penalty.has_slack_columns());
    /// assert!(InflowNonNegativityMethod::Truncation.has_slack_columns());
    /// ```
    #[must_use]
    pub fn has_slack_columns(&self) -> bool {
        self.truncates() || self.slack_is_priced()
    }

    /// Returns `true` for the methods that truncate the local inflow.
    #[must_use]
    pub(crate) fn truncates(self) -> bool {
        matches!(self, Self::Truncation | Self::TruncationWithPenalty)
    }

    /// Returns `true` for the methods whose slack columns carry a cost.
    #[must_use]
    pub(crate) fn slack_is_priced(self) -> bool {
        matches!(self, Self::Penalty | Self::TruncationWithPenalty)
    }
}

impl From<&InflowNonNegativityConfig> for InflowNonNegativityMethod {
    /// The config method is a typed enum, so typos are rejected at parse time
    /// before this total conversion runs.
    fn from(cfg: &InflowNonNegativityConfig) -> Self {
        match cfg.method {
            novomodelo_io::config::InflowNonNegativityMethod::None => {
                InflowNonNegativityMethod::None
            }
            Truncation => InflowNonNegativityMethod::Truncation,
            Penalty => InflowNonNegativityMethod::Penalty,
            TruncationWithPenalty => InflowNonNegativityMethod::TruncationWithPenalty,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::InflowNonNegativityMethod;
    use novomodelo_io::config::{
        InflowNonNegativityConfig, InflowNonNegativityMethod as CfgMethod,
    };

    #[test]
    fn predicates_follow_the_method_truth_table() {
        // (method, has_slack_columns, truncates, slack_is_priced)
        let table = [
            (InflowNonNegativityMethod::None, false, false, false),
            (InflowNonNegativityMethod::Penalty, true, false, true),
            (InflowNonNegativityMethod::Truncation, true, true, false),
            (
                InflowNonNegativityMethod::TruncationWithPenalty,
                true,
                true,
                true,
            ),
        ];
        for (method, slack, truncates, priced) in table {
            assert_eq!(method.has_slack_columns(), slack, "{method:?}");
            assert_eq!(method.truncates(), truncates, "{method:?}");
            assert_eq!(method.slack_is_priced(), priced, "{method:?}");
        }
    }

    // ── conversion from config ───────────────────────────────────────────────

    #[test]
    fn test_inflow_method_conversion_none() {
        let cfg = InflowNonNegativityConfig {
            method: CfgMethod::None,
            ..InflowNonNegativityConfig::default()
        };
        assert_eq!(
            InflowNonNegativityMethod::from(&cfg),
            InflowNonNegativityMethod::None
        );
    }

    #[test]
    fn test_inflow_method_conversion_penalty() {
        let cfg = InflowNonNegativityConfig {
            method: CfgMethod::Penalty,
            ..InflowNonNegativityConfig::default()
        };
        assert_eq!(
            InflowNonNegativityMethod::from(&cfg),
            InflowNonNegativityMethod::Penalty
        );
    }

    #[test]
    fn test_inflow_method_conversion_truncation() {
        let cfg = InflowNonNegativityConfig {
            method: CfgMethod::Truncation,
            ..InflowNonNegativityConfig::default()
        };
        assert_eq!(
            InflowNonNegativityMethod::from(&cfg),
            InflowNonNegativityMethod::Truncation
        );
    }

    #[test]
    fn test_inflow_method_conversion_truncation_with_penalty() {
        let cfg = InflowNonNegativityConfig {
            method: CfgMethod::TruncationWithPenalty,
            ..InflowNonNegativityConfig::default()
        };
        assert_eq!(
            InflowNonNegativityMethod::from(&cfg),
            InflowNonNegativityMethod::TruncationWithPenalty
        );
    }
}
