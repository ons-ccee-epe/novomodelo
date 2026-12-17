use std::collections::BTreeSet;
use std::path::Path;

use novomodelo_core::entity_label::EntityKind;
use novomodelo_core::{EntityId, EntityLabel};
use novomodelo_io::validation::EntityLocator;
#[cfg(feature = "pt-br")]
use novomodelo_io::validation::ValidationContext;
use novomodelo_io::validation::diagnostic::{
    BlockBoundsDiagnostic, BoundFamily, BoundSubject, Diagnostic, HydroDiagnostic,
};
#[cfg(feature = "pt-br")]
use novomodelo_io::validation::diagnostic::{
    SeasonDiagnostic, StagesDiagnostic, ThermalDiagnostic,
};
#[cfg(feature = "pt-br")]
use novomodelo_io::{ConstraintReason, LoadError};

#[cfg(feature = "pt-br")]
use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::pt_br::library::ENTITY_TYPES;
use crate::i18n::{DiagnosticText, ErrorText, PayloadText, WarningValue};

use super::library_warnings::library_warning_args;
#[cfg(feature = "pt-br")]
use super::named_sample;
use super::registries::{
    core_validation_error_samples, entity_label_samples, entity_locator_samples,
    load_error_samples, output_error_samples, policy_load_error_samples, sddp_error_samples,
    simulation_error_samples, stochastic_error_samples,
};

fn locate(location: &EntityLocator) -> String {
    PtBr.entity(Some(location), None)
        .expect("a located finding has an entity")
}

#[cfg(feature = "pt-br")]
#[test]
fn pt_br_entity_head_renders_the_entry_locator() {
    let mut ctx = ValidationContext::new();
    ctx.record_at(
        "system/hydros.json",
        EntityLocator::Entity {
            entity_type: "Hydro",
            id: 0,
        },
        named_sample(HydroDiagnostic::samples(), "StorageBoundsInverted"),
    );
    ctx.record_at(
        "system/seasons.json",
        EntityLocator::Season { id: 2 },
        named_sample(SeasonDiagnostic::samples(), "SeasonDurationSpread"),
    );
    ctx.record_at(
        "stages.json",
        EntityLocator::Entity {
            entity_type: "node",
            id: 4,
        },
        named_sample(StagesDiagnostic::samples(), "NodeStageNotDeclared"),
    );
    ctx.record(
        "system/thermals.json",
        Some("thermals[id=3].min_generation"),
        named_sample(ThermalDiagnostic::samples(), "GenerationBoundsInverted"),
    );
    let Err(LoadError::ConstraintError {
        reason: ConstraintReason::Findings(entries),
    }) = ctx.into_result()
    else {
        unreachable!("error findings fail the context");
    };

    let lines: Vec<String> = entries
        .iter()
        .map(|entry| {
            entry.line_at(
                PtBr.entity(entry.locator(), entry.entity.as_deref())
                    .as_deref(),
                PtBr.diagnostic(entry.diagnostic()),
            )
        })
        .collect();
    assert!(
        lines[0].contains("(UHE 0)") && !lines[0].contains("Hydro 0"),
        "{}",
        lines[0]
    );
    assert!(lines[1].contains("(período sazonal 2)"), "{}", lines[1]);
    assert!(lines[2].contains("(nó 4)"), "{}", lines[2]);
    assert!(
        lines[3].contains("(thermals[id=3].min_generation)"),
        "{}",
        lines[3]
    );

    for entry in &entries {
        assert_eq!(
            En.entity(entry.locator(), entry.entity.as_deref()),
            entry.entity
        );
    }

    let findings = PtBr.constraint_reason(&ConstraintReason::Findings(vec![entries[0].clone()]));
    assert!(
        findings.contains("(UHE 0)") && !findings.contains("Hydro 0"),
        "{findings}"
    );
}

fn rust_sources(dir: &Path, out: &mut Vec<String>) {
    for entry in std::fs::read_dir(dir).expect("source directory must be readable") {
        let path = entry.unwrap().path();
        if path.is_dir() {
            rust_sources(&path, out);
        } else if path.extension().is_some_and(|ext| ext == "rs") {
            out.push(std::fs::read_to_string(&path).unwrap());
        }
    }
}

#[test]
fn pt_br_entity_type_table_maps_every_library_label() {
    const LABEL_FIELDS: [&str; 5] = [
        "entity_type: \"",
        "source_entity_type: \"",
        "expected_type: \"",
        "target_entity: \"",
        "entity: \"",
    ];
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let mut sources = Vec::new();
    for dir in [
        "../novomodelo-io/src/validation",
        "../novomodelo-core/src/system",
    ] {
        rust_sources(&manifest.join(dir), &mut sources);
    }
    let mut labels = BTreeSet::new();
    for source in &sources {
        let production = source
            .split_once("#[cfg(test)]")
            .map_or(source.as_str(), |(head, _)| head);
        for field in LABEL_FIELDS {
            for (at, _) in production.match_indices(field) {
                let rest = &production[at + field.len()..];
                if let Some(end) = rest.find('"') {
                    labels.insert(&rest[..end]);
                }
            }
        }
    }
    let has_row = |label: &str| ENTITY_TYPES.iter().any(|(english, ..)| *english == label);
    for label in &labels {
        if label.starts_with(|c: char| c.is_ascii_uppercase()) {
            assert!(
                has_row(label),
                "{label} has no row in the entity-type table"
            );
        }
    }
    for label in ["hydro", "thermal", "stage", "node"] {
        assert!(
            has_row(label),
            "{label} has no row in the entity-type table"
        );
    }
    assert!(labels.len() >= 9, "{labels:?}");
}

const ENGLISH_TYPE_LABELS: &[&str] = &[
    "Hydro",
    "Thermal",
    "Bus",
    "Line",
    "Contract",
    "EnergyContract",
    "Pumping",
    "PumpingStation",
    "NonControllableSource",
    "GenericConstraint",
    "CorrelationEntity",
    "Stage",
    "CorrelationGroup",
];

fn english_type_label_at(text: &str, label: &str) -> Option<usize> {
    text.match_indices(label).map(|(at, _)| at).find(|&at| {
        let before = text[..at].chars().next_back();
        let after = text[at + label.len()..].strip_prefix(' ');
        before.is_none_or(|c| !(c.is_alphanumeric() || c == '_' || c == ':'))
            && after.is_some_and(|rest| {
                if label == "CorrelationGroup" {
                    rest.starts_with(|c: char| c == '\'' || c.is_ascii_alphabetic())
                } else {
                    rest.starts_with(|c: char| c.is_ascii_digit() || c == '"')
                        || rest.starts_with("(id=")
                }
            })
    })
}

#[test]
fn pt_br_renders_no_english_type_label() {
    fn owned<E>(
        samples: &[(&str, E)],
        render: impl Fn(&E) -> String,
    ) -> impl Iterator<Item = (String, String)> {
        samples
            .iter()
            .map(move |(name, sample)| ((*name).to_owned(), render(sample)))
    }

    let mut texts: Vec<(String, String)> = Vec::new();
    for (name, diagnostic) in Diagnostic::samples() {
        texts.push((name, PtBr.diagnostic(&diagnostic)));
    }
    texts.extend(
        entity_locator_samples()
            .into_iter()
            .map(|(name, locator)| (name, locate(&locator))),
    );
    texts.extend(entity_label_samples().into_iter().map(|label| {
        let name = format!("BlockBounds {label}");
        let diagnostic = Diagnostic::BlockBounds(BlockBoundsDiagnostic::BlockIdOutOfRange {
            subject: BoundSubject::Named(label),
            group_id: None,
            row_label: "bounds",
            stage_id: 2,
            block_id: 5,
            block_count: 3,
        });
        (name, PtBr.diagnostic(&diagnostic))
    }));
    let exported = [
        novomodelo_sddp::WARNING_CODES,
        novomodelo_stochastic::WARNING_CODES,
        novomodelo_io::WARNING_CODES,
    ]
    .concat();
    for (code, arg_names) in exported {
        let args = library_warning_args(code, arg_names);
        let text = PtBr
            .library_warning(code, &args)
            .expect("every exported code has a Portuguese text");
        texts.push((code.to_owned(), text));
    }
    texts.extend(owned(&sddp_error_samples(), |e| PtBr.sddp_error(e)));
    texts.extend(owned(&simulation_error_samples(), |e| {
        PtBr.simulation_error(e)
    }));
    texts.extend(owned(&stochastic_error_samples(), |e| {
        PtBr.stochastic_error(e)
    }));
    texts.extend(owned(&load_error_samples(), |e| PtBr.load_error(e)));
    texts.extend(owned(&output_error_samples(), |e| PtBr.output_error(e)));
    texts.extend(owned(&core_validation_error_samples(), |e| {
        PtBr.core_validation_error(e)
    }));
    texts.extend(owned(&policy_load_error_samples(), |e| {
        PtBr.policy_load_error(e)
    }));

    for kind in EntityKind::ALL {
        assert!(
            ENGLISH_TYPE_LABELS.contains(&kind.word()),
            "{} is not swept as an English type label",
            kind.word()
        );
    }
    let mut failures = Vec::new();
    for (name, text) in &texts {
        for label in ENGLISH_TYPE_LABELS {
            if english_type_label_at(text, label).is_some() {
                failures.push(format!("{name}: {label} in {text}"));
            }
        }
    }
    assert!(
        failures.is_empty(),
        "{} rendered texts carry an English type label:\n{}",
        failures.len(),
        failures.join("\n")
    );
}

#[test]
fn pt_br_bound_subjects_open_with_the_glossary_term() {
    for (subject, opening) in [
        (
            BoundSubject::Named(EntityLabel::thermal("ANGRA 1", EntityId(3))),
            r#"UTE "ANGRA 1" (id=3)"#,
        ),
        (
            BoundSubject::Named(EntityLabel::hydro("FURNAS", EntityId(3))),
            r#"UHE "FURNAS" (id=3)"#,
        ),
        (
            BoundSubject::Named(EntityLabel::bus("SE", EntityId(3))),
            r#"barramento "SE" (id=3)"#,
        ),
        (
            BoundSubject::ById {
                family: BoundFamily::Line,
                id: 3,
            },
            "linha 3",
        ),
        (
            BoundSubject::ById {
                family: BoundFamily::Pumping,
                id: 3,
            },
            "usina elevatória 3",
        ),
        (
            BoundSubject::ById {
                family: BoundFamily::Contract,
                id: 3,
            },
            "contrato de energia 3",
        ),
        (
            BoundSubject::ById {
                family: BoundFamily::GenericConstraint,
                id: 3,
            },
            "restrição genérica 3",
        ),
        (
            BoundSubject::ById {
                family: BoundFamily::NonControllableSource,
                id: 3,
            },
            "fonte não despachável 3",
        ),
    ] {
        let english = subject.to_string();
        let text = PtBr.diagnostic(&Diagnostic::BlockBounds(
            BlockBoundsDiagnostic::BlockIdOutOfRange {
                subject,
                group_id: None,
                row_label: "bounds",
                stage_id: 2,
                block_id: 5,
                block_count: 3,
            },
        ));
        assert!(text.starts_with(&format!("{opening}:")), "{text}");
        assert!(!text.starts_with(&english), "{text}");
    }
}

#[test]
fn pt_br_entity_labels_render_the_glossary_term_of_their_kind() {
    for (label, rendered) in [
        (
            EntityLabel::hydro("FURNAS", EntityId(3)),
            r#"UHE "FURNAS" (id=3)"#,
        ),
        (
            EntityLabel::thermal("ANGRA 1", EntityId(4)),
            r#"UTE "ANGRA 1" (id=4)"#,
        ),
        (
            EntityLabel::bus("SE", EntityId(5)),
            r#"barramento "SE" (id=5)"#,
        ),
        (
            EntityLabel::new(EntityKind::Hydro, None, EntityId(6)),
            "UHE (id=6)",
        ),
        (
            EntityLabel::new(EntityKind::Thermal, None, EntityId(7)),
            "UTE (id=7)",
        ),
        (
            EntityLabel::new(EntityKind::Bus, None, EntityId(8)),
            "barramento (id=8)",
        ),
    ] {
        let diagnostic = PtBr.diagnostic(&Diagnostic::BlockBounds(
            BlockBoundsDiagnostic::BlockIdOutOfRange {
                subject: BoundSubject::Named(label.clone()),
                group_id: None,
                row_label: "bounds",
                stage_id: 2,
                block_id: 5,
                block_count: 3,
            },
        ));
        let located = locate(&EntityLocator::Labelled { label });
        assert!(diagnostic.contains(rendered), "{diagnostic}");
        assert_eq!(located, rendered);
    }
}

#[test]
fn pt_br_entry_not_before_exit_opens_with_the_rendered_locator() {
    for (entity, opening) in [
        (
            EntityLocator::Labelled {
                label: EntityLabel::thermal("ANGRA 1", EntityId(7)),
            },
            r#"UTE "ANGRA 1" (id=7)"#,
        ),
        (
            EntityLocator::Entity {
                entity_type: "Line",
                id: 2,
            },
            "linha 2",
        ),
        (
            EntityLocator::Entity {
                entity_type: "PumpingStation",
                id: 2,
            },
            "usina elevatória 2",
        ),
    ] {
        let text = PtBr.diagnostic(&Diagnostic::Hydro(HydroDiagnostic::EntryNotBeforeExit {
            entity,
            entry_stage_id: 5,
            exit_stage_id: 2,
        }));
        assert!(
            text.starts_with(&format!(
                "{opening}: entry_stage_id (5) >= exit_stage_id (2)"
            )),
            "{text}"
        );
    }
}

#[test]
fn pt_br_std_ratio_warning_renders_the_hydro_label_with_its_glossary_term() {
    let args = [
        (
            "hydro",
            WarningValue::Text(EntityLabel::hydro("FURNAS", EntityId(3)).to_string()),
        ),
        ("season_a", WarningValue::UInt(1)),
        ("season_b", WarningValue::UInt(2)),
        ("divergence", WarningValue::Float(2.5)),
        ("user_ratio", WarningValue::Float(0.5)),
        ("estimated_ratio", WarningValue::Float(1.25)),
    ];
    let text = PtBr
        .library_warning("io.estimation.std_ratio_diverges", &args)
        .expect("the code has a Portuguese text");
    assert!(
        text.starts_with(r#"UHE "FURNAS" (id=3) período sazonal 1->2"#),
        "{text}"
    );
}
