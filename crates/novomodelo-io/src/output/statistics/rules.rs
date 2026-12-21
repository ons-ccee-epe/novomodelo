use std::fmt;

/// How a column's stage row is obtained from the raw rows of one
/// (scenario, stage, entity). A null term makes the stage value null.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlockRule {
    /// Sum of the block values, reading block rows only.
    Sum,
    /// Hours-weighted mean of the block values, reading block rows only.
    HoursWeightedMean,
    /// Value of the raw stage row, null when the entity has none.
    Stage,
    /// Value of the raw stage row when it holds one, otherwise the
    /// hours-weighted mean of the block values; reads the raw stage row first.
    StageElseHoursWeightedMean,
    /// Null stage value.
    NotAggregated,
}

impl fmt::Display for BlockRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Sum => "sum",
            Self::HoursWeightedMean => "hwm",
            Self::Stage => "stage",
            Self::StageElseHoursWeightedMean => "stage, else hwm",
            Self::NotAggregated => "none",
        })
    }
}

/// How the entities of a bus or of the system combine into one row. A null
/// term makes the aggregate null.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum EntityRule {
    /// Sum over the entities.
    Sum,
    /// The column is absent from the aggregated tables.
    NotAggregated,
}

impl fmt::Display for EntityRule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Sum => "sum",
            Self::NotAggregated => "none",
        })
    }
}

/// The block and entity rules of one Float64 column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ColumnRule {
    pub(crate) column: &'static str,
    pub(crate) block: BlockRule,
    pub(crate) entity: EntityRule,
}

#[cfg(test)]
mod tests {
    use super::{BlockRule, EntityRule};

    #[test]
    fn block_rule_tokens_are_the_published_vocabulary() {
        let tokens: Vec<String> = [
            BlockRule::Sum,
            BlockRule::HoursWeightedMean,
            BlockRule::Stage,
            BlockRule::StageElseHoursWeightedMean,
            BlockRule::NotAggregated,
        ]
        .iter()
        .map(ToString::to_string)
        .collect();
        assert_eq!(tokens, ["sum", "hwm", "stage", "stage, else hwm", "none"]);
    }

    #[test]
    fn entity_rule_tokens_are_the_published_vocabulary() {
        assert_eq!(EntityRule::Sum.to_string(), "sum");
        assert_eq!(EntityRule::NotAggregated.to_string(), "none");
    }
}
