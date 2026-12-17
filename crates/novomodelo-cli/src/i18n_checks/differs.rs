use std::collections::BTreeSet;
use std::fmt::Display;

use novomodelo_io::config::RawSamplingScheme;
use novomodelo_io::{ConstraintReason, SchemaReason, StateFamily};
use novomodelo_sddp::validation_reason::{InflowResidualWarning, PolicyLoadWarning};
use novomodelo_sddp::{
    DroppedSourceDetail, DroppedSourceGroup, ParOrderDetail, SupersetSummary, ValidationReason,
};
use novomodelo_stochastic::{
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason,
    UnsupportedNoiseMethodReason,
};

use crate::i18n::PayloadText;
use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;

use super::registries::{
    core_validation_error_samples, par_order_detail_sample, parse_detail_samples,
};
use super::{
    IDENTICAL_ALLOWED, VALIDATION_SAMPLES_KEPT_ENGLISH, area_blocks, collapse_whitespace, date,
    is_identical_allowed,
};

fn assert_en_is_display<T: Display>(samples: Vec<(&str, T)>, en: impl Fn(&T) -> String) {
    for (name, value) in samples {
        assert_eq!(
            en(&value),
            value.to_string(),
            "{name}: English is not the Display"
        );
    }
}

fn dropped_detail_in_every_family() -> DroppedSourceDetail {
    let families = [
        Some(StateFamily::HydroStorage),
        Some(StateFamily::HydroInflowLag),
        Some(StateFamily::HydroTransitBucket),
        Some(StateFamily::AnticipatedThermalState),
        None,
    ];
    DroppedSourceDetail {
        summary: SupersetSummary {
            total: 15,
            per_family: families.iter().map(|family| (*family, 3)).collect(),
        },
        groups: families
            .iter()
            .map(|family| DroppedSourceGroup {
                family: *family,
                ids: vec![1, 2],
                span: Some((date(2025, 1, 1), date(2025, 2, 1))),
            })
            .collect(),
    }
}

fn par_order_detail_per_scheme() -> [(ParOrderDetail, &'static str); 5] {
    [
        (Some(RawSamplingScheme::InSample), "in_sample"),
        (Some(RawSamplingScheme::OutOfSample), "out_of_sample"),
        (Some(RawSamplingScheme::External), "external"),
        (Some(RawSamplingScheme::Historical), "historical"),
        (None, "desconhecido"),
    ]
    .map(|(scheme, spelling)| {
        let detail = ParOrderDetail {
            scheme,
            ..par_order_detail_sample()
        };
        (detail, spelling)
    })
}

fn assert_registry_special_cases() {
    for (name, detail) in parse_detail_samples() {
        if is_identical_allowed(name) {
            assert_eq!(
                PtBr.parse_detail(&detail),
                En.parse_detail(&detail),
                "{name}: external text must be kept verbatim"
            );
        }
    }
    for (name, reason) in ConstraintReason::samples() {
        if is_identical_allowed(name) {
            assert_eq!(
                PtBr.constraint_reason(&reason),
                En.constraint_reason(&reason),
                "{name}: untranslated text must equal the English"
            );
        }
    }

    let detail = dropped_detail_in_every_family();
    let en = En.boundary_dropped_detail(&detail);
    let pt = PtBr.boundary_dropped_detail(&detail);
    assert_ne!(collapse_whitespace(&en), collapse_whitespace(&pt));
    assert_eq!(pt.lines().count(), en.lines().count());

    for (detail, spelling) in par_order_detail_per_scheme() {
        let en = En.par_order_detail(&detail);
        let pt = PtBr.par_order_detail(&detail);
        assert_ne!(
            collapse_whitespace(&en.join(" ")),
            collapse_whitespace(&pt.join(" "))
        );
        assert_eq!(pt.len(), en.len());
        assert!(pt[0].ends_with(&format!("{spelling})")), "{}", pt[0]);
    }
}

#[test]
fn en_payload_text_is_the_library_display() {
    assert_en_is_display(parse_detail_samples(), |detail| En.parse_detail(detail));
    assert_en_is_display(SchemaReason::samples(), |reason| En.schema_reason(reason));
    assert_en_is_display(ValidationReason::samples(), |reason| {
        En.validation_reason(reason)
    });
    assert_en_is_display(PolicyLoadWarning::samples(), |warning| {
        En.policy_load_warning(warning)
    });
    assert_en_is_display(InflowResidualWarning::samples(), |warning| {
        En.inflow_residual_warning(warning)
    });
    assert_en_is_display(InvalidCorrelationReason::samples(), |reason| {
        En.invalid_correlation_reason(reason)
    });
    assert_en_is_display(InvalidParParametersReason::samples(), |reason| {
        En.invalid_par_parameters_reason(reason)
    });
    assert_en_is_display(InsufficientDataReason::samples(), |reason| {
        En.insufficient_data_reason(reason)
    });
    assert_en_is_display(UnsupportedNoiseMethodReason::samples(), |reason| {
        En.unsupported_noise_method_reason(reason)
    });
    assert_en_is_display(core_validation_error_samples(), |error| {
        En.core_validation_error(error)
    });
    assert_en_is_display(ConstraintReason::samples(), |reason| {
        En.constraint_reason(reason)
    });
    assert_en_is_display(
        vec![("every family", dropped_detail_in_every_family())],
        |detail| En.boundary_dropped_detail(detail),
    );
    for (detail, _) in par_order_detail_per_scheme() {
        assert_eq!(
            En.par_order_detail(&detail),
            detail.lines(),
            "English is not lines()"
        );
    }
}

#[test]
fn pt_br_differs_from_en() {
    let kept_english = |name: &str| {
        VALIDATION_SAMPLES_KEPT_ENGLISH
            .iter()
            .any(|(kept, _)| *kept == name)
    };
    let mut equal_names = BTreeSet::new();
    for (area, blocks) in area_blocks() {
        for (block, cases) in blocks {
            for case in cases {
                let label = format!("{area}:{block}:{}", case.name);
                if case.name == "Internal" {
                    assert_eq!(
                        case.pt, case.en,
                        "{label}: internal text must be kept verbatim"
                    );
                    continue;
                }
                let (en, pt) = (collapse_whitespace(&case.en), collapse_whitespace(&case.pt));
                if en == pt {
                    equal_names.insert(case.name.clone());
                }
                if !is_identical_allowed(&case.name) && !kept_english(&case.name) {
                    assert_ne!(
                        en, pt,
                        "{label}: the Portuguese text equals the English text"
                    );
                }
                if block.starts_with("schema-reason.") && case.name.starts_with("Deserializer") {
                    assert!(
                        case.pt.starts_with("dado inválido"),
                        "{label}: not framed as invalid data: {}",
                        case.pt
                    );
                }
            }
        }
    }
    let allowed = IDENTICAL_ALLOWED
        .iter()
        .chain(VALIDATION_SAMPLES_KEPT_ENGLISH)
        .map(|(name, _)| *name);
    for name in allowed {
        assert!(
            equal_names.contains(name),
            "{name}: allowed to equal the English, but no case does"
        );
    }
    assert_registry_special_cases();
}
