//! The single owner of the `stage_id` domain-id reading.
//!
//! A study's `stage_id` is a declared domain id, not a positional index: the
//! declared ids may be negative (pre-study), gapped, or numbered `1..T`. Every
//! input file that carries a `stage_id` resolves it against the ordered study
//! stages through one [`StageIdResolver`], so the same domain id maps to the same
//! study index everywhere and an id naming no declared stage is rejected, never
//! silently re-based. Contiguity and 0-basedness are never assumed.

use std::collections::HashMap;
use std::fmt;

/// A `stage_id` that resolves to no declared study stage; `Display` is the English text.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StageResolveError {
    /// The offending `stage_id`.
    pub stage_id: i32,
    /// The declared study-stage ids in canonical study order.
    pub declared: Vec<i32>,
}

impl fmt::Display for StageResolveError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "stage_id {} resolves to no declared study stage; declared study stage ids: {:?}",
            self.stage_id, self.declared
        )
    }
}

#[cfg(any(test, feature = "test-support"))]
impl StageResolveError {
    /// One error, named by its type.
    #[must_use]
    pub fn samples() -> Vec<(&'static str, Self)> {
        vec![(
            "StageResolve",
            Self {
                stage_id: 5,
                declared: vec![0, 1],
            },
        )]
    }
}

/// Bidirectional map between a study's declared `stage_id` domain ids and their
/// canonical study-stage indices, built over the ordered study-stage id slice
/// (the `s.id` sequence in canonical study order, pre-study negative ids
/// excluded by the caller).
#[derive(Debug, Clone)]
pub struct StageIdResolver {
    by_id: HashMap<i32, usize>,
    ids: Vec<i32>,
}

impl StageIdResolver {
    /// Build a resolver over `ids`, the study stages in canonical study order.
    ///
    /// Accepts any set of distinct ids (negative, gapped, or `1..T`) and maps
    /// each to its position in `ids`; no contiguity or 0-basedness is asserted.
    #[must_use]
    pub fn from_study_stage_ids(ids: &[i32]) -> Self {
        let by_id = ids.iter().enumerate().map(|(i, &id)| (id, i)).collect();
        Self {
            by_id,
            ids: ids.to_vec(),
        }
    }

    /// Domain id → study index; `None` iff `stage_id` names no declared study stage.
    #[must_use]
    pub fn resolve(&self, stage_id: i32) -> Option<usize> {
        self.by_id.get(&stage_id).copied()
    }

    /// Study index → domain id; `None` iff `index` is out of range.
    #[must_use]
    pub fn id_at(&self, index: usize) -> Option<i32> {
        self.ids.get(index).copied()
    }

    /// The declared study-stage ids in canonical study order.
    #[must_use]
    pub fn study_stage_ids(&self) -> &[i32] {
        &self.ids
    }

    /// The `stage_id → study-index` inverse map by borrow, so existing
    /// `&HashMap<i32, usize>` consumers read the resolver's own map without
    /// deriving a second copy.
    #[must_use]
    pub fn index_map(&self) -> &HashMap<i32, usize> {
        &self.by_id
    }

    /// The canonical [`StageResolveError`] for a `stage_id` that resolves to no declared
    /// study stage. Every input file carrying an out-of-range `stage_id` reports through
    /// this one constructor so the message shape is identical regardless of which file
    /// carried it.
    #[must_use]
    pub fn unresolved_stage_id_error(&self, stage_id: i32) -> StageResolveError {
        StageResolveError {
            stage_id,
            declared: self.ids.clone(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stage_id_resolver_round_trips_and_rejects() {
        // Non-contiguous, negative, and non-0-based ids all map to their position.
        let resolver = StageIdResolver::from_study_stage_ids(&[-2, 0, 3, 7]);

        assert_eq!(resolver.resolve(-2), Some(0));
        assert_eq!(resolver.resolve(0), Some(1));
        assert_eq!(resolver.resolve(3), Some(2));
        assert_eq!(resolver.resolve(7), Some(3));

        // Ids inside the numeric span but not declared do not resolve.
        assert_eq!(resolver.resolve(1), None);
        assert_eq!(resolver.resolve(2), None);

        // id_at round-trips every declared id.
        for (i, &id) in resolver.study_stage_ids().iter().enumerate() {
            assert_eq!(resolver.id_at(i), Some(id));
            assert_eq!(resolver.resolve(id), Some(i));
        }
        assert_eq!(resolver.id_at(4), None);

        // A `1..T` deck imposes no 0-basedness.
        let one_based = StageIdResolver::from_study_stage_ids(&[1, 2, 3]);
        assert_eq!(one_based.resolve(1), Some(0));
        assert_eq!(one_based.resolve(0), None);
    }

    #[test]
    fn stage_id_resolver_index_map_matches_resolve() {
        let resolver = StageIdResolver::from_study_stage_ids(&[-2, 0, 3, 7]);
        let map = resolver.index_map();

        for &id in resolver.study_stage_ids() {
            assert_eq!(Some(map[&id]), resolver.resolve(id));
        }
        assert_eq!(map.len(), resolver.study_stage_ids().len());
    }

    #[test]
    fn unresolved_stage_id_error_names_value_and_declared_set() {
        let resolver = StageIdResolver::from_study_stage_ids(&[0, 1]);
        assert_eq!(
            resolver.unresolved_stage_id_error(5),
            StageResolveError {
                stage_id: 5,
                declared: vec![0, 1],
            }
        );
    }

    #[test]
    fn display_matches_the_pre_migration_text() {
        let table: [(StageResolveError, &str); 1] = [(
            StageResolveError {
                stage_id: 5,
                declared: vec![0, 1],
            },
            "stage_id 5 resolves to no declared study stage; declared study stage ids: [0, 1]",
        )];
        assert_eq!(table.len(), StageResolveError::samples().len());
        for (error, expected) in table {
            assert_eq!(error.to_string(), expected);
        }

        assert_eq!(
            StageResolveError {
                stage_id: -1,
                declared: vec![],
            }
            .to_string(),
            "stage_id -1 resolves to no declared study stage; declared study stage ids: []"
        );
    }
}
