use std::iter;
use std::num::NonZeroU64;
use std::path::PathBuf;

use novomodelo_core::{EntityId, EntityLabel};
use novomodelo_io::{ConstraintReason, StateFamily, StatisticsWarning};
use novomodelo_sddp::policy::{NonFiniteLocation, ResolvedGenericCoefficientsError};
use novomodelo_sddp::production::{FphaCoefficient, FphaFittingError};
use novomodelo_sddp::validation_reason::{
    EnumeratedAxis, FullFcfLoadReason, InflowResidualWarning, PolicyLoadReason, PolicyLoadWarning,
    ProductionModelReason, SetupReason,
};
use novomodelo_sddp::{
    DroppedSourceDetail, ParOrderDetail, StoredBasisMisfit, SupersetSummary, ValidationReason,
};
use novomodelo_stochastic::{
    ExternalLibraryReason, InsufficientDataReason, InvalidCorrelationReason,
    InvalidParParametersReason, OpeningTreeDataReason, UnsupportedNoiseMethodReason,
};

use crate::i18n::PayloadText;
use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;

use super::registries::{
    dropped_detail_in_every_family, dropped_source_detail_sample, par_order_detail_per_scheme,
    par_order_detail_sample, policy_load_warning_sample,
};
use super::{Case, assert_area_golden, blocks_by_arm, named_sample, registry_cases};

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
            "statistics-warning".to_owned(),
            registry_cases(
                StatisticsWarning::samples(),
                |w| En.statistics_warning(w),
                |w| PtBr.statistics_warning(w),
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
                vec![
                    (
                        "dropped_source_detail_sample",
                        dropped_source_detail_sample(),
                    ),
                    (
                        "dropped_detail_in_every_family",
                        dropped_detail_in_every_family(),
                    ),
                ],
                |d| En.boundary_dropped_detail(d),
                |d| PtBr.boundary_dropped_detail(d),
            ),
        ),
        (
            "par-order-detail".to_owned(),
            registry_cases(
                iter::once(("par_order_detail_sample", par_order_detail_sample()))
                    .chain(par_order_detail_per_scheme())
                    .collect(),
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
    cases.extend(validation_count_cases());
    cases.extend(insufficient_data_count_cases());
    cases.extend(stored_basis_count_cases());
    cases
}

fn validation_count_cases() -> Vec<Case> {
    let load = ValidationReason::PolicyLoad;
    let nodes =
        |source, current| load(PolicyLoadReason::GraphNodeCountMismatch { source, current });
    let edges =
        |source, current| load(PolicyLoadReason::GraphEdgeCountMismatch { source, current });
    let slots =
        |source, current| load(PolicyLoadReason::ManifestLengthMismatch { source, current });
    let seasons = |study, source| {
        load(PolicyLoadReason::SeasonCountMismatch {
            path: PathBuf::from("boundary"),
            study,
            source,
        })
    };
    let par_orders = |study, source| {
        load(PolicyLoadReason::ParOrderCountMismatch {
            path: PathBuf::from("boundary"),
            hydro: EntityLabel::hydro("Furnas", EntityId(7)),
            study,
            source,
        })
    };
    let in_sample = |count| {
        let mut reason = named_sample(SetupReason::samples(), "InSampleClassUnderExternalNodes");
        if let SetupReason::InSampleClassUnderExternalNodes { count: sampled, .. } = &mut reason {
            *sampled = count;
        }
        ValidationReason::Setup(reason)
    };
    registry_cases(
        vec![
            (
                "PolicyLoad.GraphNodeCountMismatch source=1 current=2",
                nodes(1, 2),
            ),
            (
                "PolicyLoad.GraphNodeCountMismatch source=2 current=1",
                nodes(2, 1),
            ),
            (
                "PolicyLoad.GraphEdgeCountMismatch source=1 current=2",
                edges(1, 2),
            ),
            (
                "PolicyLoad.GraphEdgeCountMismatch source=2 current=1",
                edges(2, 1),
            ),
            (
                "PolicyLoad.ManifestLengthMismatch source=1 current=2",
                slots(1, 2),
            ),
            (
                "PolicyLoad.ManifestLengthMismatch source=2 current=1",
                slots(2, 1),
            ),
            (
                "PolicyLoad.SeasonCountMismatch path=boundary study=1 source=2",
                seasons(1, 2),
            ),
            (
                "PolicyLoad.SeasonCountMismatch path=boundary study=2 source=1",
                seasons(2, 1),
            ),
            (
                "PolicyLoad.ParOrderCountMismatch path=boundary hydro=Furnas (id=7) study=1 \
                 source=2",
                par_orders(1, 2),
            ),
            (
                "PolicyLoad.ParOrderCountMismatch path=boundary hydro=Furnas (id=7) study=2 \
                 source=1",
                par_orders(2, 1),
            ),
            (
                "Setup.InSampleClassUnderExternalNodes count=1",
                in_sample(1),
            ),
            (
                "Setup.InSampleClassUnderExternalNodes count=2",
                in_sample(2),
            ),
        ],
        |r| En.validation_reason(r),
        |r| PtBr.validation_reason(r),
    )
}

fn insufficient_data_count_cases() -> Vec<Case> {
    let rows = |row_count, entity_count| {
        InsufficientDataReason::ExternalLibrary(
            ExternalLibraryReason::StageRowsNotMultipleOfEntities {
                class: "ncs".to_owned(),
                row_count,
                stage_index: 1,
                entity_count,
            },
        )
    };
    let openings = |openings| {
        InsufficientDataReason::OpeningTree(
            OpeningTreeDataReason::GroupStageExceedsFirstStageOpenings {
                stage_id: 3,
                openings,
                first_stage_id: 1,
                first_stage_openings: 1,
            },
        )
    };
    registry_cases(
        vec![
            (
                "ExternalLibrary.StageRowsNotMultipleOfEntities class=ncs row_count=1 \
                 stage_index=1 entity_count=2",
                rows(1, 2),
            ),
            (
                "ExternalLibrary.StageRowsNotMultipleOfEntities class=ncs row_count=2 \
                 stage_index=1 entity_count=1",
                rows(2, 1),
            ),
            (
                "OpeningTree.GroupStageExceedsFirstStageOpenings stage_id=3 openings=1 \
                 first_stage_id=1 first_stage_openings=1",
                openings(1),
            ),
            (
                "OpeningTree.GroupStageExceedsFirstStageOpenings stage_id=3 openings=2 \
                 first_stage_id=1 first_stage_openings=1",
                openings(2),
            ),
        ],
        |r| En.insufficient_data_reason(r),
        |r| PtBr.insufficient_data_reason(r),
    )
}

fn stored_basis_count_cases() -> Vec<Case> {
    let misfit = |first_reason| {
        let mut warning = policy_load_warning_sample("UnusedStoredBases::Columns");
        if let PolicyLoadWarning::UnusedStoredBases(unused) = &mut warning {
            unused.first_reason = first_reason;
        }
        warning
    };
    let columns = |found| {
        misfit(StoredBasisMisfit::Columns {
            expected: 40,
            found,
        })
    };
    let rows = |found| {
        misfit(StoredBasisMisfit::Rows {
            expected: 25,
            found,
        })
    };
    let basic = |expected, found| misfit(StoredBasisMisfit::BasicCount { expected, found });
    registry_cases(
        vec![
            (
                "UnusedStoredBases first_reason=Columns expected=40 found=1",
                columns(1),
            ),
            (
                "UnusedStoredBases first_reason=Columns expected=40 found=2",
                columns(2),
            ),
            (
                "UnusedStoredBases first_reason=Rows expected=25 found=1",
                rows(1),
            ),
            (
                "UnusedStoredBases first_reason=Rows expected=25 found=2",
                rows(2),
            ),
            (
                "UnusedStoredBases first_reason=BasicCount expected=2 found=1",
                basic(2, 1),
            ),
            (
                "UnusedStoredBases first_reason=BasicCount expected=1 found=2",
                basic(1, 2),
            ),
        ],
        |w| En.policy_load_warning(w),
        |w| PtBr.policy_load_warning(w),
    )
}

#[test]
fn run_payload_samples_match_golden() {
    assert_area_golden("unit/run-payload-samples.txt", &run_payload_sample_blocks());
}
