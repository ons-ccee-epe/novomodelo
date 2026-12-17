//! The one format in which a message names a hydro, a thermal or a bus.

use core::fmt;

use crate::{Bus, EntityId, Hydro, Thermal};

/// The kinds of entity a message cites by name and id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EntityKind {
    /// A hydro plant.
    Hydro,
    /// A thermal plant.
    Thermal,
    /// A bus.
    Bus,
}

impl EntityKind {
    /// Every kind, in declaration order.
    pub const ALL: [Self; 3] = [Self::Hydro, Self::Thermal, Self::Bus];

    /// The word a label of this kind opens with.
    #[must_use]
    pub const fn word(self) -> &'static str {
        match self {
            Self::Hydro => "Hydro",
            Self::Thermal => "Thermal",
            Self::Bus => "Bus",
        }
    }
}

/// How a user-facing message cites an entity: `Hydro "LAJES" (id=124)`.
///
/// The name is always inside double quotes, and a double quote inside the name is
/// written as `'` to keep that span closed, so the text outside quoted spans and
/// digits is the same for every entity of a kind. An entity whose name is not known
/// is cited as `Hydro (id=124)`. The label owns its name, so a typed finding, error or
/// warning can carry it.
///
/// # Examples
///
/// ```
/// use novomodelo_core::{EntityId, EntityLabel};
///
/// let label = EntityLabel::hydro("LAJES", EntityId(124));
/// assert_eq!(label.to_string(), "Hydro \"LAJES\" (id=124)");
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EntityLabel {
    kind: EntityKind,
    name: Option<String>,
    id: EntityId,
}

impl EntityLabel {
    /// Label of an entity of `kind`, named when `name` is known.
    #[must_use]
    pub fn new(kind: EntityKind, name: Option<&str>, id: EntityId) -> Self {
        Self {
            kind,
            name: name.map(str::to_owned),
            id,
        }
    }

    /// Kind of the cited entity.
    #[must_use]
    pub fn kind(&self) -> EntityKind {
        self.kind
    }

    /// Id of the cited entity.
    #[must_use]
    pub fn id(&self) -> EntityId {
        self.id
    }

    /// The label as `Display` writes it, with `word` in place of the kind word.
    #[must_use]
    pub fn display_with<'a>(&'a self, word: &'a str) -> impl fmt::Display + 'a {
        WithKindWord { label: self, word }
    }

    /// Label of a hydro plant.
    #[must_use]
    pub fn hydro(name: &str, id: EntityId) -> Self {
        Self::new(EntityKind::Hydro, Some(name), id)
    }

    /// Label of a thermal plant.
    #[must_use]
    pub fn thermal(name: &str, id: EntityId) -> Self {
        Self::new(EntityKind::Thermal, Some(name), id)
    }

    /// Label of a bus.
    #[must_use]
    pub fn bus(name: &str, id: EntityId) -> Self {
        Self::new(EntityKind::Bus, Some(name), id)
    }
}

struct WithKindWord<'a> {
    label: &'a EntityLabel,
    word: &'a str,
}

impl fmt::Display for WithKindWord<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.word)?;
        if let Some(name) = &self.label.name {
            f.write_str(" \"")?;
            for c in name.chars() {
                fmt::Write::write_char(f, if c == '"' { '\'' } else { c })?;
            }
            f.write_str("\"")?;
        }
        write!(f, " (id={})", self.label.id)
    }
}

impl fmt::Display for EntityLabel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        fmt::Display::fmt(&self.display_with(self.kind.word()), f)
    }
}

impl Hydro {
    /// How messages cite this plant.
    #[must_use]
    pub fn label(&self) -> EntityLabel {
        EntityLabel::hydro(&self.name, self.id)
    }
}

impl Thermal {
    /// How messages cite this plant.
    #[must_use]
    pub fn label(&self) -> EntityLabel {
        EntityLabel::thermal(&self.name, self.id)
    }
}

impl Bus {
    /// How messages cite this bus.
    #[must_use]
    pub fn label(&self) -> EntityLabel {
        EntityLabel::bus(&self.name, self.id)
    }
}

/// Label of the hydro `id` among `hydros`; unnamed when `id` is not among them.
#[must_use]
pub fn hydro_label(hydros: &[Hydro], id: EntityId) -> EntityLabel {
    hydros.iter().find(|h| h.id == id).map_or_else(
        || EntityLabel::new(EntityKind::Hydro, None, id),
        Hydro::label,
    )
}

/// Label of the thermal `id` among `thermals`; unnamed when `id` is not among them.
#[must_use]
pub fn thermal_label(thermals: &[Thermal], id: EntityId) -> EntityLabel {
    thermals.iter().find(|t| t.id == id).map_or_else(
        || EntityLabel::new(EntityKind::Thermal, None, id),
        Thermal::label,
    )
}

/// Label of the bus `id` among `buses`; unnamed when `id` is not among them.
#[must_use]
pub fn bus_label(buses: &[Bus], id: EntityId) -> EntityLabel {
    buses
        .iter()
        .find(|b| b.id == id)
        .map_or_else(|| EntityLabel::new(EntityKind::Bus, None, id), Bus::label)
}

#[cfg(test)]
mod tests {
    use super::{EntityKind, EntityLabel};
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
            EntityLabel::new(EntityKind::Hydro, None, EntityId(124)).to_string(),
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
    fn label_with_another_kind_word_keeps_the_name_and_its_escaping() {
        assert_eq!(
            EntityLabel::hydro("PCH \"A\"", EntityId(7))
                .display_with("Word")
                .to_string(),
            "Word \"PCH 'A'\" (id=7)"
        );
        assert_eq!(
            EntityLabel::new(EntityKind::Bus, None, EntityId(8))
                .display_with("Word")
                .to_string(),
            "Word (id=8)"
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
