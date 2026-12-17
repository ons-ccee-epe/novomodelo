//! The list of correlation groups that resolve only part of their entities.
//! Encoded as records separated by U+001E, each record holding `name`,
//! `profile`, class and comma-joined missing ids separated by U+001F.

use std::fmt;

use crate::correlation::EntityClass;

const RECORD_SEP: char = '\u{1e}';
const FIELD_SEP: char = '\u{1f}';

/// A correlation group that resolves only part of its entities.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialGroup {
    /// Group name.
    pub name: String,
    /// Name of the profile the group belongs to.
    pub profile: String,
    /// Entity class shared by the group's entities.
    pub class: EntityClass,
    /// Ids of the group's entities that carry no noise.
    pub missing: Vec<i32>,
}

impl fmt::Display for PartialGroup {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "'{}' of profile '{}' ({} id(s) {:?} carry no noise)",
            self.name,
            self.profile,
            self.class.as_str(),
            self.missing,
        )
    }
}

/// Encodes `groups` as one text value; [`decode_partial_groups`] reverses it
/// for names and profiles that contain neither separator.
#[must_use]
pub fn encode_partial_groups(groups: &[PartialGroup]) -> String {
    groups
        .iter()
        .map(|group| {
            let missing = group
                .missing
                .iter()
                .map(i32::to_string)
                .collect::<Vec<_>>()
                .join(",");
            format!(
                "{}{FIELD_SEP}{}{FIELD_SEP}{}{FIELD_SEP}{missing}",
                group.name,
                group.profile,
                group.class.as_str(),
            )
        })
        .collect::<Vec<_>>()
        .join(&RECORD_SEP.to_string())
}

/// Decodes the output of [`encode_partial_groups`]; `None` for empty or
/// malformed text.
#[must_use]
pub fn decode_partial_groups(text: &str) -> Option<Vec<PartialGroup>> {
    if text.is_empty() {
        return None;
    }
    text.split(RECORD_SEP).map(decode_record).collect()
}

fn decode_record(record: &str) -> Option<PartialGroup> {
    let mut fields = record.split(FIELD_SEP);
    let (name, profile, class, missing) = (
        fields.next()?,
        fields.next()?,
        fields.next()?,
        fields.next()?,
    );
    if fields.next().is_some() {
        return None;
    }
    let missing = if missing.is_empty() {
        Vec::new()
    } else {
        missing
            .split(',')
            .map(str::parse)
            .collect::<Result<_, _>>()
            .ok()?
    };
    Some(PartialGroup {
        name: name.to_owned(),
        profile: profile.to_owned(),
        class: EntityClass::from_wire(class)?,
        missing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn groups() -> Vec<PartialGroup> {
        vec![
            PartialGroup {
                name: "south_loads".into(),
                profile: "default".into(),
                class: EntityClass::Load,
                missing: vec![8, 9],
            },
            PartialGroup {
                name: "north".into(),
                profile: "dry".into(),
                class: EntityClass::Inflow,
                missing: vec![],
            },
        ]
    }

    #[test]
    fn display_matches_the_pre_migration_text() {
        let group = PartialGroup {
            name: "south_loads".into(),
            profile: "default".into(),
            class: EntityClass::Load,
            missing: vec![8],
        };
        assert_eq!(
            group.to_string(),
            "'south_loads' of profile 'default' (load id(s) [8] carry no noise)"
        );
    }

    #[test]
    fn encoded_groups_decode_to_the_same_groups() {
        let input = groups();
        assert_eq!(
            decode_partial_groups(&encode_partial_groups(&input)),
            Some(input)
        );
    }

    #[test]
    fn separator_in_a_name_does_not_decode() {
        for separator in ['\u{1f}', '\u{1e}'] {
            let mut input = groups();
            input[0].name = format!("a{separator}b");
            let decoded = decode_partial_groups(&encode_partial_groups(&input));
            assert!(decoded.as_ref().map(Vec::len) != Some(input.len()));
        }
    }

    #[test]
    fn malformed_text_does_not_decode() {
        for text in [
            "",
            "a",
            "a\u{1f}b\u{1f}water\u{1f}1",
            "a\u{1f}b\u{1f}load\u{1f}x",
        ] {
            assert_eq!(decode_partial_groups(text), None, "{text:?}");
        }
    }
}
