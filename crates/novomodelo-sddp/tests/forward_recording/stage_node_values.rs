//! The stage kernel returns the same stage results for the same inputs, whichever
//! caller's descriptor values drive it.

use novomodelo_io::config::{DualsExportConfig, StoppingRuleConfig, TrainingSelection};
use novomodelo_sddp::SimulationStageResult;
use novomodelo_sddp::test_support::stage_node_probe::{ProbePolicy, walk_trajectory};
use serde_json::Value;

use crate::common::build_setup_in_code_with_models;
use crate::common::in_code_studies::{FphaLagOptions, fpha_lag_study_with};

const FORWARD_PASSES: u32 = 2;
const ITERATIONS: u32 = 2;
const SCENARIO: usize = 0;
const OPENINGS: usize = 3;
const MIN_STAGES: usize = 3;
const COST_RELATIVE_TOLERANCE: f64 = 1.0e-9;
const DUAL_RELATIVE_TOLERANCE: f64 = 1.0e-7;

fn walk(policy: ProbePolicy) -> Vec<SimulationStageResult> {
    walk_exporting(policy, DualsExportConfig::Default {})
}

fn walk_exporting(policy: ProbePolicy, duals: DualsExportConfig) -> Vec<SimulationStageResult> {
    let (system, mut config, hydro_models) = fpha_lag_study_with(FphaLagOptions {
        openings: OPENINGS,
        ..FphaLagOptions::default()
    });
    config.simulation.enabled = true;
    config.exports.duals = duals;
    config.training.selection = Some(TrainingSelection::sampled(FORWARD_PASSES));
    config.training.stopping_rules = Some(vec![StoppingRuleConfig::IterationLimit {
        limit: ITERATIONS,
    }]);
    let mut setup = build_setup_in_code_with_models(system, &config, hydro_models);
    let results = walk_trajectory(&mut setup, ITERATIONS, SCENARIO, policy).unwrap();
    assert!(
        results.len() >= MIN_STAGES,
        "the walk covers {} stages, the gate needs a chain of at least {MIN_STAGES}",
        results.len()
    );
    assert!(
        results
            .iter()
            .flat_map(|stage| &stage.costs)
            .any(|cost| cost.immediate_cost > 0.0),
        "every immediate cost is zero, so a cost comparison proves nothing"
    );
    results
}

fn to_value(stage: &SimulationStageResult) -> Value {
    serde_json::to_value(stage).unwrap()
}

fn first_difference(path: &str, a: &Value, b: &Value) -> Option<String> {
    match (a, b) {
        (Value::Number(x), Value::Number(y)) if x.is_f64() || y.is_f64() => {
            (x.as_f64().map(f64::to_bits) != y.as_f64().map(f64::to_bits))
                .then(|| format!("{path}: {x} against {y}"))
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: {} rows against {}", x.len(), y.len()));
            }
            x.iter()
                .zip(y)
                .enumerate()
                .find_map(|(row, (xv, yv))| first_difference(&format!("{path}[{row}]"), xv, yv))
        }
        (Value::Object(x), Value::Object(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: {} fields against {}", x.len(), y.len()));
            }
            x.iter().find_map(|(field, xv)| match y.get(field) {
                Some(yv) => first_difference(&format!("{path}.{field}"), xv, yv),
                None => Some(format!("{path}.{field}: absent from the second result")),
            })
        }
        _ => (a != b).then(|| format!("{path}: {a} against {b}")),
    }
}

fn row_count_and_id_difference(path: &str, a: &Value, b: &Value) -> Option<String> {
    let (Value::Object(x), Value::Object(y)) = (a, b) else {
        return None;
    };
    x.iter().find_map(|(field, xv)| {
        let yv = y.get(field)?;
        let at = format!("{path}.{field}");
        match (xv, yv) {
            (Value::Array(xrows), Value::Array(yrows)) => {
                if xrows.len() != yrows.len() {
                    return Some(format!(
                        "{at}: {} rows against {}",
                        xrows.len(),
                        yrows.len()
                    ));
                }
                xrows
                    .iter()
                    .zip(yrows)
                    .enumerate()
                    .find_map(|(row, (xr, yr))| {
                        row_count_and_id_difference(&format!("{at}[{row}]"), xr, yr)
                    })
            }
            _ if field.ends_with("_id") => first_difference(&at, xv, yv),
            _ => None,
        }
    })
}

fn immediate_costs(stage: &Value) -> Vec<f64> {
    stage["costs"]
        .as_array()
        .unwrap()
        .iter()
        .map(|block| block["immediate_cost"].as_f64().unwrap())
        .collect()
}

#[test]
fn equalized_policy_values_give_identical_stage_results() {
    let policy = ProbePolicy::forward(u64::from(ITERATIONS));
    let first = walk(policy);
    let second = walk(policy);

    assert_eq!(first.len(), second.len(), "stages walked");
    for (stage, (a, b)) in first.iter().zip(&second).enumerate() {
        assert_eq!(
            first_difference(&format!("stage {stage}"), &to_value(a), &to_value(b)),
            None
        );
    }
}

#[test]
fn forward_and_simulation_values_agree_on_costs() {
    let forward = walk(ProbePolicy::forward(u64::from(ITERATIONS)));
    let simulation = walk(ProbePolicy {
        cut_set_all: false,
        ..ProbePolicy::simulation()
    });

    assert_eq!(forward.len(), simulation.len(), "stages walked");
    for (stage, (f, s)) in forward.iter().zip(&simulation).enumerate() {
        let (f, s) = (to_value(f), to_value(s));
        assert_eq!(
            row_count_and_id_difference(&format!("stage {stage}"), &f, &s),
            None
        );
        let (f_costs, s_costs) = (immediate_costs(&f), immediate_costs(&s));
        for (block, (fc, sc)) in f_costs.iter().zip(&s_costs).enumerate() {
            let scale = fc.abs().max(sc.abs());
            assert!(
                (fc - sc).abs() <= COST_RELATIVE_TOLERANCE * scale,
                "stage {stage} block {block}: forward immediate cost {fc} against simulation {sc}"
            );
        }
    }
}

/// Every number at a dual of `stage`: the `other_duals` rows and the `*_dual` columns of
/// the entity tables, keyed by where it sits.
fn dual_values(stage: &Value) -> Vec<(String, Option<f64>)> {
    let mut out = Vec::new();
    for (table, rows) in stage.as_object().unwrap() {
        let Some(rows) = rows.as_array() else {
            continue;
        };
        for (row, fields) in rows.iter().enumerate() {
            let Some(fields) = fields.as_object() else {
                continue;
            };
            for (field, value) in fields {
                if (table == "duals" && field == "dual") || field.ends_with("_dual") {
                    out.push((format!("{table}[{row}].{field}"), value.as_f64()));
                }
            }
        }
    }
    out
}

/// R7: on the same trajectory, the forward pass and the simulation write the
/// same duals: the same `duals` rows and dual columns, null where the other is
/// null, and values equal within the tolerance the stage costs agree to.
#[test]
fn forward_and_simulation_write_the_same_duals() {
    let forward = walk_exporting(
        ProbePolicy::forward(u64::from(ITERATIONS)),
        DualsExportConfig::All {},
    );
    let simulation = walk_exporting(
        ProbePolicy {
            cut_set_all: false,
            ..ProbePolicy::simulation()
        },
        DualsExportConfig::All {},
    );

    assert_eq!(forward.len(), simulation.len(), "stages walked");
    let mut compared = 0;
    for (stage, (f, s)) in forward.iter().zip(&simulation).enumerate() {
        let (f, s) = (to_value(f), to_value(s));
        assert_eq!(
            row_count_and_id_difference(&format!("stage {stage}"), &f, &s),
            None
        );
        assert_eq!(
            f["duals"].as_array().unwrap().len(),
            s["duals"].as_array().unwrap().len()
        );
        for (fr, sr) in f["duals"]
            .as_array()
            .unwrap()
            .iter()
            .zip(s["duals"].as_array().unwrap())
        {
            for key in ["family", "block_id", "entity_id", "cell", "element", "unit"] {
                assert_eq!(fr[key], sr[key], "stage {stage}: duals row key {key}");
            }
        }
        let (fd, sd) = (dual_values(&f), dual_values(&s));
        assert_eq!(fd.len(), sd.len(), "stage {stage}: dual fields");
        for ((at, fv), (_, sv)) in fd.iter().zip(&sd) {
            match (fv, sv) {
                (Some(fv), Some(sv)) => {
                    let scale = fv.abs().max(sv.abs()).max(1.0);
                    assert!(
                        (fv - sv).abs() <= DUAL_RELATIVE_TOLERANCE * scale,
                        "stage {stage} {at}: forward {fv} against simulation {sv}"
                    );
                    compared += 1;
                }
                (None, None) => {}
                _ => panic!("stage {stage} {at}: forward {fv:?} against simulation {sv:?}"),
            }
        }
    }
    assert!(compared > 0, "no dual was compared");
    let families: std::collections::BTreeSet<_> = forward
        .iter()
        .flat_map(|stage| &stage.duals)
        .map(|dual| dual.family.name())
        .collect();
    assert!(
        families.contains("fpha") && families.contains("cuts"),
        "the forward pass writes the FPHA plane and cut duals: {families:?}"
    );
}
