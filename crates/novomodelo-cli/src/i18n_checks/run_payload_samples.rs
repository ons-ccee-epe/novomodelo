use std::num::NonZeroU64;

use novomodelo_core::{EntityId, EntityLabel};
use novomodelo_io::{ConstraintReason, StateFamily};
use novomodelo_sddp::policy::{NonFiniteLocation, ResolvedGenericCoefficientsError};
use novomodelo_sddp::production::{FphaCoefficient, FphaFittingError};
use novomodelo_sddp::validation_reason::{
    EnumeratedAxis, FullFcfLoadReason, InflowResidualWarning, PolicyLoadWarning,
    ProductionModelReason, SetupReason,
};
use novomodelo_sddp::{DroppedSourceDetail, ParOrderDetail, SupersetSummary, ValidationReason};
use novomodelo_stochastic::{
    InsufficientDataReason, InvalidCorrelationReason, InvalidParParametersReason,
    UnsupportedNoiseMethodReason,
};

use crate::i18n::PayloadText;
use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;

use super::registries::{dropped_source_detail_sample, par_order_detail_sample};
use super::{Case, assert_area_golden, blocks_by_arm, registry_cases};

pub(super) fn run_payload_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let mut blocks: Vec<(String, Vec<Case>)> = blocks_by_arm(
        ValidationReason::samples(),
        |r| En.validation_reason(r),
        |r| PtBr.validation_reason(r),
    )
    .into_iter()
    .map(|(arm, cases)| (format!("validation-reason.{arm}"), cases))
    .collect();
    blocks.extend([
        (
            "policy-load-warning".to_owned(),
            registry_cases(
                PolicyLoadWarning::samples(),
                |w| En.policy_load_warning(w),
                |w| PtBr.policy_load_warning(w),
            ),
        ),
        (
            "inflow-residual-warning".to_owned(),
            registry_cases(
                InflowResidualWarning::samples(),
                |w| En.inflow_residual_warning(w),
                |w| PtBr.inflow_residual_warning(w),
            ),
        ),
        (
            "boundary-dropped-detail".to_owned(),
            registry_cases(
                vec![(
                    "dropped_source_detail_sample",
                    dropped_source_detail_sample(),
                )],
                |d| En.boundary_dropped_detail(d),
                |d| PtBr.boundary_dropped_detail(d),
            ),
        ),
        (
            "par-order-detail".to_owned(),
            registry_cases(
                vec![("par_order_detail_sample", par_order_detail_sample())],
                |d| En.par_order_detail(d).join("\n"),
                |d| PtBr.par_order_detail(d).join("\n"),
            ),
        ),
        (
            "invalid-correlation-reason".to_owned(),
            registry_cases(
                InvalidCorrelationReason::samples(),
                |r| En.invalid_correlation_reason(r),
                |r| PtBr.invalid_correlation_reason(r),
            ),
        ),
        (
            "invalid-par-parameters-reason".to_owned(),
            registry_cases(
                InvalidParParametersReason::samples(),
                |r| En.invalid_par_parameters_reason(r),
                |r| PtBr.invalid_par_parameters_reason(r),
            ),
        ),
        (
            "insufficient-data-reason".to_owned(),
            registry_cases(
                InsufficientDataReason::samples(),
                |r| En.insufficient_data_reason(r),
                |r| PtBr.insufficient_data_reason(r),
            ),
        ),
        (
            "unsupported-noise-method-reason".to_owned(),
            registry_cases(
                UnsupportedNoiseMethodReason::samples(),
                |r| En.unsupported_noise_method_reason(r),
                |r| PtBr.unsupported_noise_method_reason(r),
            ),
        ),
        ("extra".to_owned(), extra_run_payload_cases()),
    ]);
    blocks
}

fn extra_run_payload_cases() -> Vec<Case> {
    let non_finite = |location| {
        ValidationReason::Setup(SetupReason::GenericCoefficients(
            ResolvedGenericCoefficientsError::NonFinite {
                constraint_id: 500,
                constraint_name: "ramp".to_owned(),
                location,
                value: f64::INFINITY,
                stage_id: 4,
                block: 1,
            },
        ))
    };
    let whole = |stored| {
        ValidationReason::FullFcfLoad(FullFcfLoadReason::ResumeNeedsWholeStateHistory { stored })
    };
    let short = |window, stored| {
        ValidationReason::FullFcfLoad(FullFcfLoadReason::ResumeStateWindowTooShort {
            window: NonZeroU64::new(window).expect("the window is nonzero"),
            stored,
        })
    };
    let invalid_coefficient = |coefficient| {
        ValidationReason::ProductionModel(ProductionModelReason::FphaFitting(
            FphaFittingError::InvalidCoefficient {
                hydro: EntityLabel::hydro("Furnas", EntityId(3)),
                plane_index: 2,
                coefficient,
                value: -0.01,
            },
        ))
    };
    let mut cases = registry_cases(
        vec![
            (
                "Setup.GenericCoefficients.NonFinite constraint_id=500 constraint_name=ramp \
                 location=EndpointShift value=inf stage_id=4 block=1",
                non_finite(NonFiniteLocation::EndpointShift),
            ),
            (
                "Setup.GenericCoefficients.NonFinite constraint_id=500 constraint_name=ramp \
                 location=LowerBound value=inf stage_id=4 block=1",
                non_finite(NonFiniteLocation::LowerBound),
            ),
            (
                "Setup.EnumeratedCountExceedsU32 axis=Simulation derived=7",
                ValidationReason::Setup(SetupReason::EnumeratedCountExceedsU32 {
                    axis: EnumeratedAxis::Simulation,
                    derived: 7,
                }),
            ),
            (
                "FullFcfLoad.ResumeNeedsWholeStateHistory stored=1",
                whole(1),
            ),
            (
                "FullFcfLoad.ResumeNeedsWholeStateHistory stored=3",
                whole(3),
            ),
            (
                "FullFcfLoad.ResumeStateWindowTooShort window=1 stored=3",
                short(1, 3),
            ),
            (
                "FullFcfLoad.ResumeStateWindowTooShort window=3 stored=1",
                short(3, 1),
            ),
            (
                "ProductionModel.FphaFitting.InvalidCoefficient hydro_name=Furnas plane_index=2 \
                 coefficient=GammaV value=-0.01",
                invalid_coefficient(FphaCoefficient::GammaV),
            ),
            (
                "ProductionModel.FphaFitting.InvalidCoefficient hydro_name=Furnas plane_index=2 \
                 coefficient=GammaQ value=-0.01",
                invalid_coefficient(FphaCoefficient::GammaQ),
            ),
            (
                "ProductionModel.FphaFitting.InvalidCoefficient hydro_name=Furnas plane_index=2 \
                 coefficient=GammaS value=-0.01",
                invalid_coefficient(FphaCoefficient::GammaS),
            ),
        ],
        |r| En.validation_reason(r),
        |r| PtBr.validation_reason(r),
    );
    let superset = |total| DroppedSourceDetail {
        summary: SupersetSummary {
            total,
            per_family: vec![(Some(StateFamily::HydroStorage), total)],
        },
        ..dropped_source_detail_sample()
    };
    cases.extend(registry_cases(
        vec![
            (
                "DroppedSourceDetail total=1 per_family=[(HydroStorage, 1)]",
                superset(1),
            ),
            (
                "DroppedSourceDetail total=2 per_family=[(HydroStorage, 2)]",
                superset(2),
            ),
        ],
        |d| En.boundary_dropped_detail(d),
        |d| PtBr.boundary_dropped_detail(d),
    ));
    let par_order = |total| ParOrderDetail {
        total,
        ..par_order_detail_sample()
    };
    cases.extend(registry_cases(
        vec![
            ("ParOrderDetail total=1", par_order(1)),
            ("ParOrderDetail total=2", par_order(2)),
        ],
        |d| En.par_order_detail(d).join("\n"),
        |d| PtBr.par_order_detail(d).join("\n"),
    ));
    cases.extend(registry_cases(
        vec![
            (
                "EstimationStatsUncovered hydro_ids=[3]",
                ConstraintReason::EstimationStatsUncovered {
                    hydro_ids: vec![EntityId(3)],
                },
            ),
            (
                "EstimationStatsUncovered hydro_ids=[3, 5]",
                ConstraintReason::EstimationStatsUncovered {
                    hydro_ids: vec![EntityId(3), EntityId(5)],
                },
            ),
        ],
        |r| En.constraint_reason(r),
        |r| PtBr.constraint_reason(r),
    ));
    cases
}

#[test]
fn run_payload_samples_match_golden() {
    assert_area_golden("unit/run-payload-samples.txt", &run_payload_sample_blocks());
}
