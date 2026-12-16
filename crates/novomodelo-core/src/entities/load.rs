//! Load entity — demand served at a bus.

use crate::EntityId;

/// Demand served at a bus; several loads may share the same bus.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Load {
    /// Unique load identifier.
    pub id: EntityId,
    /// Human-readable load name.
    pub name: String,
    /// Bus at which this load is served.
    pub bus_id: EntityId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{LoadSpec, make_load};

    #[test]
    fn test_load_construction() {
        let load = make_load(LoadSpec {
            id: 3,
            name: "SE".into(),
            bus_id: 1,
        });

        assert_eq!(load.id, EntityId::from(3));
        assert_eq!(load.name, "SE");
        assert_eq!(load.bus_id, EntityId::from(1));
    }
}
