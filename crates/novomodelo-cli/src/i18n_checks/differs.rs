use std::collections::BTreeSet;
use std::fmt::Display;

use novomodelo_io::{ConstraintReason, SchemaReason};
use novomodelo_sddp::ValidationReason;
use novomodelo_sddp::validation_reason::{InflowResidualWarning, PolicyLoadWarning};
use novomodelo_stochastic::{
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason,
    UnsupportedNoiseMethodReason,
};

use crate::i18n::PayloadText;
use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;

use super::registries::{
    core_validation_error_samples, dropped_detail_in_every_family, par_order_detail_per_scheme,
    parse_detail_samples,
};
use super::{
    IDENTICAL_ALLOWED, VALIDATION_SAMPLES_KEPT_ENGLISH, area_blocks, collapse_whitespace,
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
        vec![(
            "dropped_detail_in_every_family",
            dropped_detail_in_every_family(),
        )],
        |detail| En.boundary_dropped_detail(detail),
    );
    for (name, detail) in par_order_detail_per_scheme() {
        assert_eq!(
            En.par_order_detail(&detail),
            detail.lines(),
            "{name}: English is not lines()"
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
