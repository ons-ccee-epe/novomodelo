use novomodelo_core::{EntityId, EntityLabel};
use novomodelo_io::validation::diagnostic::{
    BlockBoundsDiagnostic, BoundFamily, BoundSubject, Diagnostic, HydroDiagnostic,
    ThermalDiagnostic,
};

use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{DiagnosticText, WarningValue};

use super::{Case, assert_area_golden, blocks_by_arm, registry_cases};

pub(super) fn diagnostic_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let mut blocks = blocks_by_arm(
        Diagnostic::samples(),
        |diagnostic| En.diagnostic(diagnostic),
        |diagnostic| PtBr.diagnostic(diagnostic),
    );
    blocks.push(("extra".to_owned(), extra_diagnostic_cases()));
    blocks
}

fn extra_diagnostic_cases() -> Vec<Case> {
    let named = [
        EntityLabel::thermal("ANGRA 1", EntityId(3)),
        EntityLabel::hydro("FURNAS", EntityId(3)),
        EntityLabel::bus("SE", EntityId(3)),
    ]
    .map(BoundSubject::Named);
    let by_id = [
        BoundFamily::Line,
        BoundFamily::Pumping,
        BoundFamily::Contract,
        BoundFamily::GenericConstraint,
        BoundFamily::NonControllableSource,
    ]
    .map(|family| BoundSubject::ById { family, id: 3 });
    let mut values: Vec<(String, Diagnostic)> = named
        .into_iter()
        .chain(by_id)
        .map(|subject| {
            (
                format!(
                    "block_bounds.BlockIdOutOfRange subject={subject:?} group_id=None \
                 row_label=bounds stage_id=2 block_id=5 block_count=3"
                ),
                Diagnostic::BlockBounds(BlockBoundsDiagnostic::BlockIdOutOfRange {
                    subject,
                    group_id: None,
                    row_label: "bounds",
                    stage_id: 2,
                    block_id: 5,
                    block_count: 3,
                }),
            )
        })
        .collect();
    values.push((
        "thermal.CommitmentsCoverStagesBeyondLead thermal=ANGRA 1 (id=7) legacy_format=false \
         leading_stage_count=1 stage_ids=[1]"
            .to_owned(),
        Diagnostic::Thermal(ThermalDiagnostic::CommitmentsCoverStagesBeyondLead {
            thermal: EntityLabel::thermal("ANGRA 1", EntityId(7)),
            legacy_format: false,
            leading_stage_count: 1,
            stage_ids: vec![1],
        }),
    ));
    for legacy_format in [true, false] {
        values.push((
            format!(
                "thermal.CommitmentsMissing thermal=ANGRA 1 (id=7) legacy_format={legacy_format}"
            ),
            Diagnostic::Thermal(ThermalDiagnostic::CommitmentsMissing {
                thermal: EntityLabel::thermal("ANGRA 1", EntityId(7)),
                legacy_format,
            }),
        ));
        values.push((
            format!(
                "thermal.CommitmentsForUnanticipatedThermal thermal=ANGRA 1 (id=7) \
                 legacy_format={legacy_format}"
            ),
            Diagnostic::Thermal(ThermalDiagnostic::CommitmentsForUnanticipatedThermal {
                thermal: EntityLabel::thermal("ANGRA 1", EntityId(7)),
                legacy_format,
            }),
        ));
    }
    for legacy_format in [true, false] {
        values.push((
            format!(
                "hydro.FillingSeedNotBelowDeadVolume hydro=FURNAS (id=3) legacy_format={legacy_format} \
                 seed=120.5 min_storage_hm3=100.0"
            ),
            Diagnostic::Hydro(HydroDiagnostic::FillingSeedNotBelowDeadVolume {
                hydro: EntityLabel::hydro("FURNAS", EntityId(3)),
                legacy_format,
                seed: 120.5,
                min_storage_hm3: 100.0,
            }),
        ));
    }
    let mut cases = registry_cases(
        values,
        |diagnostic| En.diagnostic(diagnostic),
        |diagnostic| PtBr.diagnostic(diagnostic),
    );
    let code = "sddp.setup.anticipated_thermal_sub_stage_lead";
    let args = [
        ("thermal_id", WarningValue::UInt(7)),
        ("thermal_name", WarningValue::Text("Angra".to_owned())),
        ("stage", WarningValue::UInt(3)),
    ];
    cases.push(Case {
        name: format!("library_warning {code} thermal_id=7 thermal_name=Angra stage=3"),
        en: format!("{:?}", En.library_warning(code, &args)),
        pt: format!("{:?}", PtBr.library_warning(code, &args)),
    });
    cases
}

#[test]
fn diagnostic_samples_match_golden() {
    assert_area_golden("unit/diagnostic-samples.txt", &diagnostic_sample_blocks());
}
