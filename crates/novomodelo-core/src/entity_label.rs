//! The one format in which a message names a hydro, a thermal or a bus.

use core::fmt;

use crate::{Bus, EntityId, Hydro, Thermal};

/// How a user-facing message cites an entity: `Hydro "LAJES" (id=124)`.
///
/// The name is always inside double quotes, and a double quote inside the name is
/// written as `'` to keep that span closed, so the text outside quoted spans and
/// digits is the same for every entity of a kind. An entity whose name is not known
/// is cited as `Hydro (id=124)`.
///
/// # Examples
///
/// ```
/// use novomodelo_core::{EntityId, EntityLabel};
///
/// let label = EntityLabel::hydro("LAJES", EntityId(124));
/// assert_eq!(label.to_string(), "Hydro \"LAJES\" (id=124)");
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntityLabel<'a> {
    kind: &'a str,
    name: Option<&'a str>,
    id: EntityId,
}

impl<'a> EntityLabel<'a> {
    /// Kind word for a hydro plant.
    pub const HYDRO: &'static str = "Hydro";
    /// Kind word for a thermal plant.
    pub const THERMAL: &'static str = "Thermal";
    /// Kind word for a bus.
    pub const BUS: &'static str = "Bus";

    /// Label of a named entity of `kind`.
    #[must_use]
    pub fn new(kind: &'a str, name: &'a str, id: EntityId) -> Self {
        Self {
            kind,
            name: Some(name),
            id,
        }
    }

    /// Label of an entity of `kind` whose name is not known.
    #[must_use]
    pub fn unnamed(kind: &'a str, id: EntityId) -> Self {
        Self {
            kind,
            name: None,
            id,
        }
    }

    /// Label of an entity of `kind`, named when `name` is known.
    #[must_use]
    pub fn optionally_named(kind: &'a str, name: Option<&'a str>, id: EntityId) -> Self {
        Self { kind, name, id }
    }

    /// Id of the cited entity.
    #[must_use]
    pub fn id(&self) -> EntityId {
        self.id
    }

    /// Label of a hydro plant.
    #[must_use]
    pub fn hydro(name: &'a str, id: EntityId) -> Self {
        Self::new(Self::HYDRO, name, id)
    }

    /// Label of a thermal plant.
    #[must_use]
    pub fn thermal(name: &'a str, id: EntityId) -> Self {
        Self::new(Self::THERMAL, name, id)
    }

    /// Label of a bus.
    #[must_use]
    pub fn bus(name: &'a str, id: EntityId) -> Self {
        Self::new(Self::BUS, name, id)
    }
}

impl fmt::Display for EntityLabel<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.kind)?;
        if let Some(name) = self.name {
            f.write_str(" \"")?;
            for c in name.chars() {
                fmt::Write::write_char(f, if c == '"' { '\'' } else { c })?;
            }
            f.write_str("\"")?;
        }
        write!(f, " (id={})", self.id)
    }
}

impl Hydro {
    /// How messages cite this plant.
    #[must_use]
    pub fn label(&self) -> EntityLabel<'_> {
        EntityLabel::hydro(&self.name, self.id)
    }
}

impl Thermal {
    /// How messages cite this plant.
    #[must_use]
    pub fn label(&self) -> EntityLabel<'_> {
        EntityLabel::thermal(&self.name, self.id)
    }
}

impl Bus {
    /// How messages cite this bus.
    #[must_use]
    pub fn label(&self) -> EntityLabel<'_> {
        EntityLabel::bus(&self.name, self.id)
    }
}

/// Label of the hydro `id` among `hydros`; unnamed when `id` is not among them.
#[must_use]
pub fn hydro_label(hydros: &[Hydro], id: EntityId) -> EntityLabel<'_> {
    hydros.iter().find(|h| h.id == id).map_or_else(
        || EntityLabel::unnamed(EntityLabel::HYDRO, id),
        Hydro::label,
    )
}

/// Label of the thermal `id` among `thermals`; unnamed when `id` is not among them.
#[must_use]
pub fn thermal_label(thermals: &[Thermal], id: EntityId) -> EntityLabel<'_> {
    thermals.iter().find(|t| t.id == id).map_or_else(
        || EntityLabel::unnamed(EntityLabel::THERMAL, id),
        Thermal::label,
    )
}

/// Label of the bus `id` among `buses`; unnamed when `id` is not among them.
#[must_use]
pub fn bus_label(buses: &[Bus], id: EntityId) -> EntityLabel<'_> {
    buses
        .iter()
        .find(|b| b.id == id)
        .map_or_else(|| EntityLabel::unnamed(EntityLabel::BUS, id), Bus::label)
}

#[cfg(test)]
mod tests {
    use super::EntityLabel;
    use crate::EntityId;

    /// `message` without its quoted spans (`'…'`, `"…"`, `` `…` ``) and its numbers.
    fn diagnostic_grouping_key(message: &str) -> String {
        let chars: Vec<char> = message.chars().collect();
        let mut key = String::new();
        let mut i = 0;
        while i < chars.len() {
            let c = chars[i];
            if matches!(c, '\'' | '"' | '`')
                && let Some(len) = chars[i + 1..].iter().position(|&d| d == c)
            {
                key.push('…');
                i += len + 2;
            } else if c.is_ascii_digit() {
                while i < chars.len() && chars[i].is_ascii_digit() {
                    i += 1;
                }
                if i + 1 < chars.len() && chars[i] == '.' && chars[i + 1].is_ascii_digit() {
                    i += 1;
                    while i < chars.len() && chars[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                key.push('…');
            } else {
                key.push(c);
                i += 1;
            }
        }
        key
    }

    #[test]
    fn label_cites_the_quoted_name_then_the_id() {
        assert_eq!(
            EntityLabel::hydro("LAJES", EntityId(124)).to_string(),
            "Hydro \"LAJES\" (id=124)"
        );
        assert_eq!(
            EntityLabel::thermal("ANGRA 1", EntityId(1)).to_string(),
            "Thermal \"ANGRA 1\" (id=1)"
        );
        assert_eq!(
            EntityLabel::bus("SE", EntityId(1)).to_string(),
            "Bus \"SE\" (id=1)"
        );
    }

    #[test]
    fn label_of_an_unknown_name_cites_the_id_alone() {
        assert_eq!(
            EntityLabel::unnamed(EntityLabel::HYDRO, EntityId(124)).to_string(),
            "Hydro (id=124)"
        );
    }

    #[test]
    fn label_keeps_an_empty_name_as_an_empty_quoted_span() {
        assert_eq!(
            EntityLabel::bus("", EntityId(3)).to_string(),
            "Bus \"\" (id=3)"
        );
    }

    #[test]
    fn label_writes_a_double_quote_in_the_name_as_an_apostrophe() {
        assert_eq!(
            EntityLabel::hydro("PCH \"A\"", EntityId(7)).to_string(),
            "Hydro \"PCH 'A'\" (id=7)"
        );
    }

    #[test]
    fn messages_about_different_entities_share_one_grouping_key() {
        let names = [
            ("LAJES", 124),
            ("ANGRA 1", 1),
            ("", 3),
            ("PCH \"A\"", 7),
            ("D'AGUA 2.5", 6),
            ("B. `X`", 40),
        ];
        let message = |name: &str, id: i32| {
            format!(
                "{}: min_storage_hm3 (10.5) exceeds max_storage_hm3 (2)",
                EntityLabel::hydro(name, EntityId(id))
            )
        };
        let expected = "Hydro … (id=…): min_storage_hm… (…) exceeds max_storage_hm… (…)";
        for (name, id) in names {
            assert_eq!(
                diagnostic_grouping_key(&message(name, id)),
                expected,
                "name {name:?}"
            );
        }
    }

    #[test]
    fn lookup_labels_fall_back_to_the_id_when_the_entity_is_absent() {
        let hydros = [crate::test_support::make_hydro(
            crate::test_support::HydroSpec {
                id: 6,
                name: "FURNAS".to_string(),
                ..Default::default()
            },
        )];
        assert_eq!(
            super::hydro_label(&hydros, EntityId(6)).to_string(),
            "Hydro \"FURNAS\" (id=6)"
        );
        assert_eq!(
            super::hydro_label(&hydros, EntityId(99)).to_string(),
            "Hydro (id=99)"
        );
    }
}
