/// Stable identifiers of the `tracing` warnings and errors this crate emits, each with the names
/// of its `arg.*` fields in site order. The CLI translates events by these codes; a released
/// code never changes.
pub const WARNING_CODES: &[(&str, &[&str])] = &[
    ("sddp.training.fused_terminal_slice_missing", &[]),
    (
        "sddp.lp.inert_plant_floor_override",
        &[
            "hydro_id",
            "hydro_name",
            "field",
            "n_stages",
            "first_stage_id",
        ],
    ),
    (
        "sddp.convergence.lower_bound_above_upper_bound",
        &["iteration", "lower_bound", "upper_bound"],
    ),
    ("sddp.setup.inflow_lag_resolution_step", &["stage_id"]),
    (
        "sddp.setup.max_active_below_forward_passes",
        &["max_active", "forward_passes"],
    ),
    (
        "sddp.setup.cost_scale_factor_outside_advisory_range",
        &["cost_scale_factor", "advisory_min", "advisory_max"],
    ),
    (
        "sddp.setup.anticipated_thermal_sub_stage_lead",
        &["thermal_id", "thermal_name", "stage"],
    ),
    (
        "sddp.setup.post_study_delivery_without_boundary",
        &["count", "thermals"],
    ),
    ("sddp.setup.training_enumerated_simulation_sampled", &[]),
    ("sddp.setup.simulation_enumerated_training_sampled", &[]),
    (
        "sddp.production.fpha_no_turbine_capacity",
        &[
            "hydro_name",
            "hydro_id",
            "max_turbined_m3s",
            "max_generation_mw",
        ],
    ),
    (
        "sddp.production.fpha_fit_deviation",
        &[
            "hydro_name",
            "stage_id",
            "deviation_percent",
            "mean_abs_mw",
            "max_abs_mw",
        ],
    ),
    (
        "sddp.production.evaporation_without_geometry",
        &["hydro_name", "hydro_id"],
    ),
    (
        "sddp.production.evaporation_zero_area",
        &["hydro_name", "hydro_id"],
    ),
    ("sddp.solve.stage_lp_hard_generic_constraints", &["ids"]),
];

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    use super::WARNING_CODES;

    fn collect_sources(dir: &Path, out: &mut Vec<(String, String)>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect_sources(&path, out);
            } else if path.extension().is_some_and(|ext| ext == "rs")
                && path
                    .file_name()
                    .is_some_and(|name| name != "warning_codes.rs")
            {
                out.push((
                    path.display().to_string(),
                    fs::read_to_string(&path).unwrap(),
                ));
            }
        }
    }

    #[test]
    fn warning_codes_match_the_sources() {
        let mut sources = Vec::new();
        collect_sources(
            &Path::new(env!("CARGO_MANIFEST_DIR")).join("src"),
            &mut sources,
        );

        let needle = "code = \"";
        let mut found: Vec<(&str, &str)> = Vec::new();
        for (path, text) in &sources {
            for (at, _) in text.match_indices(needle) {
                let rest = &text[at + needle.len()..];
                found.push((&rest[..rest.find('"').unwrap()], path));
            }
        }

        let source_codes: BTreeSet<&str> = found.iter().map(|(code, _)| *code).collect();
        assert_eq!(
            source_codes.len(),
            found.len(),
            "a code is used at more than one site"
        );
        let listed_codes: BTreeSet<&str> = WARNING_CODES.iter().map(|(code, _)| *code).collect();
        assert_eq!(
            listed_codes.len(),
            WARNING_CODES.len(),
            "a code is listed twice"
        );
        assert_eq!(source_codes, listed_codes);

        for (code, args) in WARNING_CODES {
            let (_, path) = found.iter().find(|(found, _)| found == code).unwrap();
            let text = &sources.iter().find(|(p, _)| p == path).unwrap().1;
            for arg in *args {
                assert!(
                    text.contains(&format!("arg.{arg} = ")),
                    "{code}: argument `{arg}` is absent from {path}"
                );
            }
        }
    }
}
