use novomodelo_sddp::SddpError;

use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{ErrorText, PayloadText};

use super::registries::{
    backend_error_samples, comm_error_samples, load_error_samples, output_error_samples,
    policy_load_error_samples, sddp_error_samples, simulation_error_samples,
    statistics_error_samples, stochastic_error_samples, validation_reason_sample,
};
use super::{Case, assert_area_golden, registry_cases};

pub(super) fn library_error_sample_blocks() -> Vec<(String, Vec<Case>)> {
    vec![
        (
            "load-error".to_owned(),
            registry_cases(
                load_error_samples(),
                |e| En.load_error(e),
                |e| PtBr.load_error(e),
            ),
        ),
        (
            "output-error".to_owned(),
            registry_cases(
                output_error_samples(),
                |e| En.output_error(e),
                |e| PtBr.output_error(e),
            ),
        ),
        (
            "statistics-error".to_owned(),
            registry_cases(
                statistics_error_samples(),
                |e| En.statistics_error(e),
                |e| PtBr.statistics_error(e),
            ),
        ),
        (
            "comm-error".to_owned(),
            registry_cases(
                comm_error_samples(),
                |e| En.comm_error(e),
                |e| PtBr.comm_error(e),
            ),
        ),
        (
            "backend-error".to_owned(),
            registry_cases(
                backend_error_samples(),
                |e| En.backend_error(e),
                |e| PtBr.backend_error(e),
            ),
        ),
        (
            "sddp-error".to_owned(),
            registry_cases(
                sddp_error_samples(),
                |e| En.sddp_error(e),
                |e| PtBr.sddp_error(e),
            ),
        ),
        (
            "simulation-error".to_owned(),
            registry_cases(
                simulation_error_samples(),
                |e| En.simulation_error(e),
                |e| PtBr.simulation_error(e),
            ),
        ),
        (
            "stochastic-error".to_owned(),
            registry_cases(
                stochastic_error_samples(),
                |e| En.stochastic_error(e),
                |e| PtBr.stochastic_error(e),
            ),
        ),
        (
            "policy-load-error".to_owned(),
            registry_cases(
                policy_load_error_samples(),
                |e| En.policy_load_error(e),
                |e| PtBr.policy_load_error(e),
            ),
        ),
        ("extra".to_owned(), extra_library_error_cases()),
    ]
}

fn extra_library_error_cases() -> Vec<Case> {
    let reason = || validation_reason_sample("LognormalUnsupportedCombinations");
    let mut cases = registry_cases(
        vec![(
            "ValidationReason LognormalUnsupportedCombinations",
            reason(),
        )],
        |r| En.validation_reason(r),
        |r| PtBr.validation_reason(r),
    );
    cases.extend(registry_cases(
        vec![(
            "SddpError::Validation LognormalUnsupportedCombinations",
            SddpError::Validation(reason()),
        )],
        |e| En.sddp_error(e),
        |e| PtBr.sddp_error(e),
    ));
    cases
}

#[test]
fn library_error_samples_match_golden() {
    assert_area_golden(
        "unit/library-error-samples.txt",
        &library_error_sample_blocks(),
    );
}
