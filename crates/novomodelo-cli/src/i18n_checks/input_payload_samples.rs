use novomodelo_io::deficit_curve::DeficitCurveDefect;
use novomodelo_io::schema_reason::column::{ColumnReason, RetiredColumnInstruction};
use novomodelo_io::schema_reason::common::{CommonReason, CycleKind};
use novomodelo_io::schema_reason::config::ConfigReason;
use novomodelo_io::schema_reason::penalties::PenaltiesReason;
use novomodelo_io::schema_reason::stages::StagesReason;
use novomodelo_io::{ConstraintReason, SchemaReason};

use crate::i18n::PayloadText;
use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;

use super::registries::{core_validation_error_samples, parse_detail_samples};
use super::{Case, assert_area_golden, blocks_by_arm, date, registry_cases};

pub(super) fn input_payload_sample_blocks() -> Vec<(String, Vec<Case>)> {
    let mut blocks = vec![(
        "parse-detail".to_owned(),
        registry_cases(
            parse_detail_samples(),
            |d| En.parse_detail(d),
            |d| PtBr.parse_detail(d),
        ),
    )];
    blocks.extend(
        blocks_by_arm(
            SchemaReason::samples(),
            |r| En.schema_reason(r),
            |r| PtBr.schema_reason(r),
        )
        .into_iter()
        .map(|(arm, cases)| (format!("schema-reason.{arm}"), cases)),
    );
    blocks.push((
        "core-validation-error".to_owned(),
        registry_cases(
            core_validation_error_samples(),
            |e| En.core_validation_error(e),
            |e| PtBr.core_validation_error(e),
        ),
    ));
    blocks.extend(
        blocks_by_arm(
            ConstraintReason::samples(),
            |r| En.constraint_reason(r),
            |r| PtBr.constraint_reason(r),
        )
        .into_iter()
        .map(|(arm, cases)| (format!("constraint-reason.{arm}"), cases)),
    );
    blocks.push((
        "deficit-curve-defect".to_owned(),
        registry_cases(
            DeficitCurveDefect::samples()
                .into_iter()
                .map(|(name, defect)| {
                    (
                        name,
                        SchemaReason::Penalties(PenaltiesReason::DeficitCurve { defect }),
                    )
                })
                .collect(),
            |r| En.schema_reason(r),
            |r| PtBr.schema_reason(r),
        ),
    ));
    blocks.push(("extra".to_owned(), extra_input_payload_cases()));
    blocks
}

fn extra_input_payload_cases() -> Vec<Case> {
    registry_cases(
        vec![
            (
                "Config.CheckpointIntervalZero found=None",
                SchemaReason::Config(ConfigReason::CheckpointIntervalZero { found: None }),
            ),
            (
                "Stages.PostStudyIdOutOfOrder start_date=date(2025, 1, 1) id=13 expected=None",
                SchemaReason::Stages(StagesReason::PostStudyIdOutOfOrder {
                    start_date: date(2025, 1, 1),
                    id: 13,
                    expected: None,
                }),
            ),
            (
                "Common.ReferenceCycle kind=ExpressionParameter path=[x, y, x]",
                SchemaReason::Common(Box::new(CommonReason::ReferenceCycle {
                    kind: CycleKind::ExpressionParameter,
                    path: ["x", "y", "x"].map(str::to_owned).to_vec(),
                })),
            ),
            (
                "Column.RetiredColumn name=reference_volume_hm3 instruction=ReferenceVolumeMoved",
                SchemaReason::Column(ColumnReason::RetiredColumn {
                    name: "reference_volume_hm3".to_owned(),
                    instruction: RetiredColumnInstruction::ReferenceVolumeMoved,
                }),
            ),
        ],
        |r| En.schema_reason(r),
        |r| PtBr.schema_reason(r),
    )
}

#[test]
fn input_payload_samples_match_golden() {
    assert_area_golden(
        "unit/input-payload-samples.txt",
        &input_payload_sample_blocks(),
    );
}
