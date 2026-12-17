use std::collections::BTreeSet;

use novomodelo_core::{EntityId, EntityLabel};
use novomodelo_stochastic::EntityClass;
use novomodelo_stochastic::correlation::partial_groups::{PartialGroup, encode_partial_groups};

use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{Active, DiagnosticText, WarningValue};

pub(super) const NOISE_METHOD_CODE: &str =
    "stochastic.sampling.out_of_sample_noise_method_not_implemented";

pub(super) fn noise_method_args(
    methods: &str,
    count: u64,
    stage_ids: &str,
) -> [(&'static str, WarningValue); 4] {
    [
        ("class", WarningValue::Text("inflow".to_owned())),
        ("count", WarningValue::UInt(count)),
        ("methods", WarningValue::Text(methods.to_owned())),
        ("stage_ids", WarningValue::Text(stage_ids.to_owned())),
    ]
}

pub(super) const GROUPS_CODE: &str = "stochastic.correlation.groups_partially_resolved";

pub(super) fn sample_groups() -> [PartialGroup; 2] {
    [
        PartialGroup {
            name: "south_loads".to_owned(),
            profile: "default".to_owned(),
            class: EntityClass::Load,
            missing: vec![8, 9],
        },
        PartialGroup {
            name: "north".to_owned(),
            profile: "dry".to_owned(),
            class: EntityClass::Inflow,
            missing: vec![3],
        },
    ]
}

pub(super) fn groups_args(
    groups: &[PartialGroup],
    count: u64,
) -> [(&'static str, WarningValue); 2] {
    [
        ("groups", WarningValue::Text(encode_partial_groups(groups))),
        ("count", WarningValue::UInt(count)),
    ]
}

#[test]
fn pt_br_groups_warning_falls_back_on_undecodable_groups() {
    let garbage = [
        ("groups", WarningValue::Text("garbage".to_owned())),
        ("count", WarningValue::UInt(1)),
    ];
    assert_eq!(PtBr.library_warning(GROUPS_CODE, &garbage), None);
    let mismatched = groups_args(&sample_groups()[..1], 2);
    assert_eq!(PtBr.library_warning(GROUPS_CODE, &mismatched), None);
}

#[test]
fn warning_arg_lines_match_golden() {
    let cases: Vec<(&str, Vec<String>)> = [
        (
            "noise-method-one",
            NOISE_METHOD_CODE,
            Vec::from(noise_method_args("selective", 1, "[3]")),
        ),
        (
            "noise-method-two",
            NOISE_METHOD_CODE,
            Vec::from(noise_method_args(
                "selective,historical_residuals",
                2,
                "[3, 4]",
            )),
        ),
        (
            "groups-one",
            GROUPS_CODE,
            Vec::from(groups_args(&sample_groups()[..1], 1)),
        ),
        (
            "groups-two",
            GROUPS_CODE,
            Vec::from(groups_args(&sample_groups(), 2)),
        ),
    ]
    .into_iter()
    .map(|(name, code, args)| {
        (
            name,
            vec![format!("{:?}", Active.library_warning(code, &args))],
        )
    })
    .collect();
    crate::golden::assert_golden(
        "unit/warning-arg-lines.txt",
        &crate::golden::render_cases(&cases),
    );
}

const STOCK_FRAGMENTS: &[(&str, &str)] = &[
    (
        "sddp.training.fused_terminal_slice_missing",
        "slice missing for",
    ),
    (
        "sddp.lp.inert_plant_floor_override",
        "the override has no effect",
    ),
    (
        "sddp.convergence.lower_bound_above_upper_bound",
        "is above the upper bound",
    ),
    (
        "sddp.setup.inflow_lag_resolution_step",
        "step from months to quarters",
    ),
    ("sddp.setup.max_active_below_forward_passes", "is less than"),
    (
        "sddp.setup.cost_scale_factor_outside_advisory_range",
        "is outside the advisory range",
    ),
    (
        "sddp.setup.anticipated_thermal_sub_stage_lead",
        "resolves to a",
    ),
    (
        "sddp.setup.post_study_delivery_without_boundary",
        "resolve a post-study",
    ),
    (
        "sddp.setup.training_enumerated_simulation_sampled",
        "exact lower bound from exhaustive",
    ),
    (
        "sddp.setup.simulation_enumerated_training_sampled",
        "weighted census simulation statistics are available",
    ),
    (
        "sddp.production.fpha_no_turbine_capacity",
        "has no turbine capacity",
    ),
    (
        "sddp.production.fpha_fit_deviation",
        "from the exact production function",
    ),
    (
        "sddp.production.evaporation_without_geometry",
        "but no geometry data",
    ),
    (
        "sddp.production.evaporation_zero_area",
        "disabling evaporation",
    ),
    (
        "sddp.solve.stage_lp_hard_generic_constraints",
        "without slack",
    ),
    (
        "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes",
        "has fewer scenarios",
    ),
    (
        "stochastic.sampling.fewer_windows_than_forward_passes",
        "historical sampling will repeat windows",
    ),
    (
        "stochastic.sampling.historical_library_fewer_windows_than_forward_passes",
        "windows will be reused",
    ),
    (
        "stochastic.sampling.out_of_sample_noise_method_not_implemented",
        "not implemented in the forward pass",
    ),
    (
        "stochastic.correlation.jacobi_not_converged",
        "did not converge",
    ),
    (
        "stochastic.correlation.groups_partially_resolved",
        "resolve only part of their entities",
    ),
    (
        "stochastic.tree.moment_matching_untouched_coordinates",
        "as drawn",
    ),
    (
        "stochastic.tree.moment_matching_copy_opening_count_mismatch",
        "copy a noise-group stage",
    ),
    (
        "stochastic.tree.external_scenarios_below_branching_factor",
        "raw scenarios",
    ),
    (
        "stochastic.tree.historical_windows_below_branching_factor",
        "historical windows",
    ),
    (
        "stochastic.estimation.majority_negative_observations",
        "majority negative observations",
    ),
    (
        "stochastic.estimation.constant_series",
        "has constant series",
    ),
    (
        "stochastic.estimation.near_zero_standardized_variance",
        "standardized inflow variance",
    ),
    ("io.estimation.std_ratio_diverges", "std ratio diverges"),
];

const LABEL_WARNING_ARGS: &[(&str, &str)] = &[("io.estimation.std_ratio_diverges", "hydro")];

pub(super) fn library_warning_args(
    code: &str,
    arg_names: &[&'static str],
) -> Vec<(&'static str, WarningValue)> {
    if code == GROUPS_CODE {
        Vec::from(groups_args(&sample_groups()[..1], 1))
    } else {
        numeric_warning_args(code, arg_names, |_| 1)
    }
}

/// [`library_warning_args`] with a value of its own for each argument, so a text that reads one
/// argument in place of another shows it.
pub(super) fn distinct_library_warning_args(
    code: &str,
    arg_names: &[&'static str],
) -> Vec<(&'static str, WarningValue)> {
    if code == GROUPS_CODE {
        Vec::from(groups_args(&sample_groups(), 2))
    } else {
        numeric_warning_args(code, arg_names, |index| 1001 + index)
    }
}

fn numeric_warning_args(
    code: &str,
    arg_names: &[&'static str],
    value: impl Fn(u64) -> u64,
) -> Vec<(&'static str, WarningValue)> {
    arg_names
        .iter()
        .zip(0..)
        .map(|(name, index)| {
            let value = if LABEL_WARNING_ARGS.contains(&(code, *name)) {
                WarningValue::Text(EntityLabel::hydro("Furnas", EntityId(5)).to_string())
            } else {
                WarningValue::UInt(value(index))
            };
            (*name, value)
        })
        .collect()
}

#[test]
fn pt_br_translates_every_library_warning_code() {
    let exported = [
        novomodelo_sddp::WARNING_CODES,
        novomodelo_stochastic::WARNING_CODES,
        novomodelo_io::WARNING_CODES,
    ]
    .concat();
    let exported_codes: BTreeSet<&str> = exported.iter().map(|(code, _)| *code).collect();
    let fragment_codes: BTreeSet<&str> = STOCK_FRAGMENTS.iter().map(|(code, _)| *code).collect();
    assert_eq!(
        exported.len(),
        exported_codes.len(),
        "duplicate exported code"
    );
    assert_eq!(
        STOCK_FRAGMENTS.len(),
        fragment_codes.len(),
        "duplicate fragment code"
    );
    assert_eq!(
        exported_codes, fragment_codes,
        "the fragment table and the exported code lists differ"
    );
    for (code, arg_names) in exported {
        let args = library_warning_args(code, arg_names);
        assert!(
            En.library_warning(code, &args).is_none(),
            "{code}: the English locale must leave the stock text"
        );
        let text = PtBr.library_warning(code, &args);
        assert!(text.is_some(), "{code}: no Portuguese text");
        let text = text.unwrap().to_lowercase();
        let (_, fragment) = STOCK_FRAGMENTS
            .iter()
            .find(|(fragment_code, _)| *fragment_code == code)
            .unwrap();
        assert!(
            !text.contains(fragment),
            "{code}: the Portuguese text contains the English fragment `{fragment}`"
        );
    }
}

fn assert_text_carries_args(code: &str, args: &[(&'static str, WarningValue)]) {
    let text = PtBr
        .library_warning(code, args)
        .expect("the code has a Portuguese text");
    for (name, value) in args {
        assert!(
            text.contains(&value.to_string()),
            "{code}: the text omits `{name}`: {text}"
        );
    }
}

#[test]
fn pt_br_correlation_warnings_carry_their_field_values() {
    let cases: [(&str, [(&'static str, WarningValue); 3]); 4] = [
        (
            "stochastic.correlation.jacobi_not_converged",
            [
                ("dim", WarningValue::UInt(7)),
                ("max_sweeps", WarningValue::UInt(100)),
                ("off_diagonal_norm", WarningValue::Float(0.25)),
            ],
        ),
        (
            "stochastic.estimation.majority_negative_observations",
            [
                ("hydro_id", WarningValue::Int(12)),
                ("season", WarningValue::UInt(3)),
                ("negative_fraction", WarningValue::Float(0.75)),
            ],
        ),
        (
            "stochastic.estimation.constant_series",
            [
                ("hydro_id", WarningValue::Int(12)),
                ("season", WarningValue::UInt(3)),
                ("value", WarningValue::Float(42.5)),
            ],
        ),
        (
            "stochastic.estimation.near_zero_standardized_variance",
            [
                ("hydro_id", WarningValue::Int(12)),
                ("season", WarningValue::UInt(3)),
                ("series_std", WarningValue::Float(0.000_125)),
            ],
        ),
    ];
    for (code, args) in cases {
        assert_text_carries_args(code, &args);
    }
}

#[test]
fn pt_br_sampling_and_tree_warnings_carry_their_field_values() {
    let cases: [(&str, [(&'static str, WarningValue); 3]); 3] = [
        (
            "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes",
            [
                ("entity_class", WarningValue::Text("load".to_owned())),
                ("n_scenarios", WarningValue::UInt(4_201)),
                ("forward_passes", WarningValue::UInt(6_302)),
            ],
        ),
        (
            "stochastic.tree.external_scenarios_below_branching_factor",
            [
                ("raw_scenarios", WarningValue::UInt(7_301)),
                ("branching_factor", WarningValue::UInt(8_402)),
                ("stage_id", WarningValue::Int(9_503)),
            ],
        ),
        (
            "stochastic.tree.historical_windows_below_branching_factor",
            [
                ("n_windows", WarningValue::UInt(5_101)),
                ("branching_factor", WarningValue::UInt(8_402)),
                ("stage_id", WarningValue::Int(9_503)),
            ],
        ),
    ];
    for (code, args) in cases {
        assert_text_carries_args(code, &args);
    }
}

#[test]
fn pt_br_sddp_warnings_carry_their_field_values() {
    let cases: [(&str, Vec<(&'static str, WarningValue)>); 2] = [
        (
            "sddp.solve.stage_lp_hard_generic_constraints",
            vec![
                ("stage", WarningValue::UInt(4)),
                ("scenario", WarningValue::UInt(9)),
                ("iteration", WarningValue::UInt(17)),
                ("constraints", WarningValue::Text("[3, 5]".to_owned())),
            ],
        ),
        (
            "sddp.training.fused_terminal_slice_missing",
            vec![("node", WarningValue::UInt(6))],
        ),
    ];
    for (code, args) in cases {
        assert_text_carries_args(code, &args);
    }
}
