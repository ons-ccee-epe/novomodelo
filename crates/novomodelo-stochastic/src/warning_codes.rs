/// Stable identifiers of the `tracing` warnings this crate emits, each with the names of its
/// `arg.*` fields in site order. The CLI translates events by these codes; a released code
/// never changes.
pub const WARNING_CODES: &[(&str, &[&str])] = &[
    (
        "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes",
        &["class", "n_scenarios", "forward_passes"],
    ),
    (
        "stochastic.sampling.fewer_windows_than_forward_passes",
        &["n_windows", "forward_passes"],
    ),
    (
        "stochastic.sampling.historical_library_fewer_windows_than_forward_passes",
        &["n_windows", "forward_passes"],
    ),
    (
        "stochastic.sampling.out_of_sample_noise_method_not_implemented",
        &["class", "count", "methods", "stage_ids"],
    ),
    ("stochastic.correlation.jacobi_not_converged", &[]),
    (
        "stochastic.correlation.groups_partially_resolved",
        &["groups"],
    ),
    (
        "stochastic.tree.moment_matching_untouched_coordinates",
        &["coordinates", "stages"],
    ),
    (
        "stochastic.tree.moment_matching_copy_opening_count_mismatch",
        &["stages"],
    ),
    (
        "stochastic.tree.external_scenarios_below_branching_factor",
        &["raw_scenarios", "branching_factor"],
    ),
    (
        "stochastic.tree.historical_windows_below_branching_factor",
        &["n_windows", "branching_factor"],
    ),
    ("stochastic.estimation.majority_negative_observations", &[]),
    ("stochastic.estimation.constant_series", &[]),
    ("stochastic.estimation.near_zero_standardized_variance", &[]),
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
