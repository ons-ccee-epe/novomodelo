use std::collections::BTreeSet;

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

fn assert_registry_special_cases() {
    for (name, detail) in parse_detail_samples() {
        let en = En.parse_detail(&detail);
        assert_eq!(en, detail.to_string(), "{name}: English is not the Display");
        if is_identical_allowed(name) {
            assert_eq!(
                PtBr.parse_detail(&detail),
                en,
                "{name}: external text must be kept verbatim"
            );
        }
    }
    for (name, reason) in SchemaReason::samples() {
        assert_eq!(
            En.schema_reason(&reason),
            reason.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, reason) in ValidationReason::samples() {
        assert_eq!(
            En.validation_reason(&reason),
            reason.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, warning) in PolicyLoadWarning::samples() {
        assert_eq!(
            En.policy_load_warning(&warning),
            warning.to_string(),
            "{name}: English is not the Display"
        );
        if let PolicyLoadWarning::UnusedStoredBases(unused) = &warning {
            let pt = PtBr.policy_load_warning(&warning);
            let prefix = format!("bases armazenadas não usadas: {} ", unused.count);
            assert!(pt.starts_with(&prefix), "{name}: {pt}");
        }
    }
    for (name, warning) in InflowResidualWarning::samples() {
        assert_eq!(
            En.inflow_residual_warning(&warning),
            warning.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, reason) in InvalidCorrelationReason::samples() {
        assert_eq!(
            En.invalid_correlation_reason(&reason),
            reason.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, reason) in InvalidParParametersReason::samples() {
        assert_eq!(
            En.invalid_par_parameters_reason(&reason),
            reason.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, reason) in InsufficientDataReason::samples() {
        assert_eq!(
            En.insufficient_data_reason(&reason),
            reason.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, reason) in UnsupportedNoiseMethodReason::samples() {
        assert_eq!(
            En.unsupported_noise_method_reason(&reason),
            reason.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, error) in core_validation_error_samples() {
        assert_eq!(
            En.core_validation_error(&error),
            error.to_string(),
            "{name}: English is not the Display"
        );
    }
    for (name, reason) in ConstraintReason::samples() {
        let en = En.constraint_reason(&reason);
        assert_eq!(en, reason.to_string(), "{name}: English is not the Display");
        if is_identical_allowed(name) {
            assert_eq!(
                PtBr.constraint_reason(&reason),
                en,
                "{name}: untranslated text must equal the English"
            );
        }
    }

    let families = [
        Some(StateFamily::HydroStorage),
        Some(StateFamily::HydroInflowLag),
        Some(StateFamily::HydroTransitBucket),
        Some(StateFamily::AnticipatedThermalState),
        None,
    ];
    let detail = DroppedSourceDetail {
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
    };
    let en = En.boundary_dropped_detail(&detail);
    assert_eq!(en, detail.to_string(), "English is not the Display");
    let pt = PtBr.boundary_dropped_detail(&detail);
    assert_ne!(collapse_whitespace(&en), collapse_whitespace(&pt));
    assert_eq!(pt.lines().count(), en.lines().count());
    assert!(pt.contains("@ [2025-01-01, 2025-02-01)"), "{pt}");

    for (scheme, spelling) in [
        (Some(RawSamplingScheme::InSample), "in_sample"),
        (Some(RawSamplingScheme::OutOfSample), "out_of_sample"),
        (Some(RawSamplingScheme::External), "external"),
        (Some(RawSamplingScheme::Historical), "historical"),
        (None, "desconhecido"),
    ] {
        let detail = ParOrderDetail {
            scheme,
            ..par_order_detail_sample()
        };
        let en = En.par_order_detail(&detail);
        assert_eq!(en, detail.lines(), "English is not lines()");
        let pt = PtBr.par_order_detail(&detail);
        assert_ne!(
            collapse_whitespace(&en.join(" ")),
            collapse_whitespace(&pt.join(" "))
        );
        assert_eq!(pt.len(), en.len());
        assert!(pt[0].ends_with(&format!("{spelling})")), "{}", pt[0]);
        assert!(pt[1].starts_with("  UHE \"Furnas\" (id=4) "), "{}", pt[1]);
        assert_eq!(pt[2], "... e mais 2");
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
