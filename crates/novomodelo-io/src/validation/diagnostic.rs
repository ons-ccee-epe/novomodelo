//! Typed validation findings.
//!
//! A [`Diagnostic`] carries the values of one finding and the [`ValidationRule`] it reports;
//! its [`Display`](std::fmt::Display) is the English text. A consumer that renders another
//! language matches the enum exhaustively and the families it holds, keyed to the rule ids.
//! A layer records one through [`ValidationContext::record`](super::ValidationContext::record).

use std::fmt;

use super::rules::ValidationRule;

pub use super::structural::StructuralDiagnostic;

/// A validation finding.
#[derive(Debug, Clone, PartialEq)]
pub enum Diagnostic {
    /// Layer 1: presence of case files.
    Structural(StructuralDiagnostic),
    /// A finding not yet typed, carrying its English text.
    Legacy {
        /// The rule the finding reports.
        rule: &'static ValidationRule,
        /// The English text.
        message: String,
    },
}

impl Diagnostic {
    /// The rule this finding reports.
    #[must_use]
    pub fn rule(&self) -> &'static ValidationRule {
        match self {
            Self::Structural(diagnostic) => diagnostic.rule(),
            Self::Legacy { rule, .. } => rule,
        }
    }

    /// Every family's samples, named `<family>.<Variant>`.
    #[cfg(any(test, feature = "test-support"))]
    #[must_use]
    pub fn samples() -> Vec<(String, Self)> {
        [("structural", StructuralDiagnostic::samples())]
            .into_iter()
            .flat_map(|(family, samples)| {
                samples
                    .into_iter()
                    .map(move |(variant, sample)| (format!("{family}.{variant}"), sample.into()))
            })
            .collect()
    }
}

impl fmt::Display for Diagnostic {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Structural(diagnostic) => fmt::Display::fmt(diagnostic, f),
            Self::Legacy { message, .. } => f.write_str(message),
        }
    }
}

impl From<StructuralDiagnostic> for Diagnostic {
    fn from(diagnostic: StructuralDiagnostic) -> Self {
        Self::Structural(diagnostic)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// `(family, family source, family enum)`, one row per family enum.
    const FAMILY_SOURCES: &[(&str, &str, &str)] = &[(
        "structural",
        include_str!("structural.rs"),
        "StructuralDiagnostic",
    )];

    fn variant_names(source: &str, enum_name: &str) -> BTreeSet<String> {
        let header = format!("pub enum {enum_name} {{");
        source
            .lines()
            .skip_while(|line| *line != header)
            .skip(1)
            .take_while(|line| *line != "}")
            .filter_map(|line| {
                let name = line.strip_prefix("    ")?;
                name.starts_with(|c: char| c.is_ascii_uppercase()).then(|| {
                    name.chars()
                        .take_while(char::is_ascii_alphanumeric)
                        .collect()
                })
            })
            .collect()
    }

    #[test]
    fn every_family_variant_has_a_sample() {
        let catalog = Diagnostic::samples();
        for (family, source, enum_name) in FAMILY_SOURCES {
            let prefix = format!("{family}.");
            let sampled: Vec<&str> = catalog
                .iter()
                .filter_map(|(name, _)| name.strip_prefix(&prefix))
                .collect();
            let sampled_set: BTreeSet<&str> = sampled.iter().copied().collect();
            assert_eq!(
                sampled.len(),
                sampled_set.len(),
                "{family}: duplicate sample names"
            );
            let declared = variant_names(source, enum_name);
            let declared_set: BTreeSet<&str> = declared.iter().map(String::as_str).collect();
            assert_eq!(
                declared_set, sampled_set,
                "{family}: `{enum_name}` variants and samples differ"
            );
        }
    }
}
