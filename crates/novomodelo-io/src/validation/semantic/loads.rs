//! Layer 5b — format rules of the four per-load data files (the series, the
//! seasonal statistics, the block profile and the external scenarios), and the
//! rule that each load is declared by exactly one source.
//!
//! The `scenario_id` set of each external class and stage stays with
//! `check_external_library_coherence`; the coverage rule here only asks each
//! load of the external file to appear at every (stage, scenario) pair the file
//! carries.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Display;
use std::path::Path;

use novomodelo_core::Stage;
use novomodelo_core::scenario::SamplingScheme;

use crate::StageIdResolver;

use super::super::{
    ValidationContext, rules,
    schema::{LOAD_BLOCK_FACTORS_FILE, ParsedData},
};

const LOADS_FILE: &str = "system/loads.json";
const LOAD_SERIES_FILE: &str = "system/load_series.parquet";
const LOAD_STATS_FILE: &str = "scenarios/load_seasonal_stats.parquet";
const EXTERNAL_LOAD_FILE: &str = "scenarios/external_load_scenarios.parquet";

const PROFILE_MEAN_TOLERANCE: f64 = 1e-4;

/// Runs every load-file format rule and the single-declaration rules; no rule
/// short-circuits another.
pub(super) fn check_load_files(data: &ParsedData, ctx: &mut ValidationContext) {
    check_format_rules(data, ctx);
    check_single_declaration(data, ctx);
}

fn check_format_rules(data: &ParsedData, ctx: &mut ValidationContext) {
    let study_ids: Vec<i32> = data
        .stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| s.id)
        .collect();
    let resolver = StageIdResolver::from_study_stage_ids(&study_ids);

    check_duplicate_keys(data, ctx);
    check_negative_values(data, ctx);
    check_stage_coverage(data, &resolver, ctx);
    check_external_coverage(data, &resolver, ctx);
    warn_rows_outside_study(data, &resolver, ctx);
    warn_negative_external_values(data, ctx);
    warn_profile_mean_not_one(data, ctx);
}

/// The external file is absent here: its parser already refuses a repeated key.
fn check_duplicate_keys(data: &ParsedData, ctx: &mut ValidationContext) {
    emit_duplicates(
        LOAD_SERIES_FILE,
        data.load_series.iter().map(|r| (r.load_id.0, r.stage_id)),
        |&(load, stage)| format!("load_id={load}, stage_id={stage}"),
        ctx,
    );
    emit_duplicates(
        LOAD_STATS_FILE,
        data.load_seasonal_stats
            .iter()
            .map(|r| (r.load_id.0, r.stage_id)),
        |&(load, stage)| format!("load_id={load}, stage_id={stage}"),
        ctx,
    );
    emit_duplicates(
        LOAD_BLOCK_FACTORS_FILE,
        data.load_factors.iter().flat_map(|e| {
            e.block_factors
                .iter()
                .map(move |bf| (e.load_id.0, e.stage_id, bf.block_id))
        }),
        |&(load, stage, block)| format!("load_id={load}, stage_id={stage}, block_id={block}"),
        ctx,
    );
}

/// One finding per repeated key, in key order.
fn emit_duplicates<K: Ord>(
    file: &str,
    keys: impl Iterator<Item = K>,
    describe: impl Fn(&K) -> String,
    ctx: &mut ValidationContext,
) {
    let mut counts: BTreeMap<K, usize> = BTreeMap::new();
    for key in keys {
        *counts.entry(key).or_insert(0) += 1;
    }
    for (key, count) in counts.into_iter().filter(|&(_, count)| count > 1) {
        let key = describe(&key);
        ctx.emit(
            &rules::SEMANTIC_LOAD_FILE_DUPLICATE_KEY,
            file,
            Some(key.clone()),
            format!("{file}: key ({key}) appears {count} times"),
        );
    }
}

fn check_negative_values(data: &ParsedData, ctx: &mut ValidationContext) {
    for row in &data.load_series {
        emit_negative(
            LOAD_SERIES_FILE,
            format!("load_id={}, stage_id={}", row.load_id.0, row.stage_id),
            "value_mw",
            row.value_mw,
            ctx,
        );
    }
    for row in &data.load_seasonal_stats {
        emit_negative(
            LOAD_STATS_FILE,
            format!("load_id={}, stage_id={}", row.load_id.0, row.stage_id),
            "mean_mw",
            row.mean_mw,
            ctx,
        );
    }
    for entry in &data.load_factors {
        for bf in &entry.block_factors {
            emit_negative(
                LOAD_BLOCK_FACTORS_FILE,
                format!(
                    "load_id={}, stage_id={}, block_id={}",
                    entry.load_id.0, entry.stage_id, bf.block_id
                ),
                "factor",
                bf.factor,
                ctx,
            );
        }
    }
}

fn emit_negative(file: &str, key: String, column: &str, value: f64, ctx: &mut ValidationContext) {
    if value < 0.0 {
        let message = format!("{file}: row ({key}) has {column} = {value}, which is negative");
        ctx.emit(
            &rules::SEMANTIC_LOAD_VALUE_NEGATIVE,
            file,
            Some(key),
            message,
        );
    }
}

fn check_stage_coverage(
    data: &ParsedData,
    resolver: &StageIdResolver,
    ctx: &mut ValidationContext,
) {
    emit_missing_stages(
        LOAD_SERIES_FILE,
        data.load_series.iter().map(|r| (r.load_id.0, r.stage_id)),
        resolver,
        ctx,
    );
    emit_missing_stages(
        LOAD_STATS_FILE,
        data.load_seasonal_stats
            .iter()
            .map(|r| (r.load_id.0, r.stage_id)),
        resolver,
        ctx,
    );
}

/// One finding per load whose rows miss a study stage, naming the first one.
fn emit_missing_stages(
    file: &str,
    rows: impl Iterator<Item = (i32, i32)>,
    resolver: &StageIdResolver,
    ctx: &mut ValidationContext,
) {
    let mut stages_by_load: BTreeMap<i32, HashSet<i32>> = BTreeMap::new();
    for (load, stage) in rows {
        stages_by_load.entry(load).or_default().insert(stage);
    }
    for (load, stages) in &stages_by_load {
        let Some(missing) = resolver
            .study_stage_ids()
            .iter()
            .find(|id| !stages.contains(id))
        else {
            continue;
        };
        ctx.emit(
            &rules::SEMANTIC_LOAD_STAGE_COVERAGE,
            file,
            Some(format!("load_id={load}")),
            format!("{file}: load {load} has no row for study stage {missing}"),
        );
    }
}

/// Runs when a phase resolves the load class to the external scheme: under
/// `in_sample` training the file may still feed the simulation.
fn check_external_coverage(
    data: &ParsedData,
    resolver: &StageIdResolver,
    ctx: &mut ValidationContext,
) {
    if !external_load_scheme_in_use(data) {
        return;
    }

    let mut library: BTreeSet<(usize, i32)> = BTreeSet::new();
    let mut pairs_by_load: BTreeMap<i32, HashSet<(usize, i32)>> = BTreeMap::new();
    for row in &data.external_load_scenarios {
        let Some(stage_idx) = resolver.resolve(row.stage_id) else {
            continue;
        };
        library.insert((stage_idx, row.scenario_id));
        pairs_by_load
            .entry(row.load_id.0)
            .or_default()
            .insert((stage_idx, row.scenario_id));
    }

    for (load, pairs) in &pairs_by_load {
        let Some(&(stage_idx, scenario)) = library.iter().find(|pair| !pairs.contains(pair)) else {
            continue;
        };
        let stage = resolver.id_at(stage_idx).unwrap_or_default();
        ctx.emit(
            &rules::SEMANTIC_LOAD_STAGE_COVERAGE,
            EXTERNAL_LOAD_FILE,
            Some(format!("load_id={load}")),
            format!(
                "{EXTERNAL_LOAD_FILE}: load {load} has no row for stage {stage}, scenario \
                 {scenario} of the external library"
            ),
        );
    }
}

fn external_load_scheme_in_use(data: &ParsedData) -> bool {
    phase_load_schemes(data)
        .iter()
        .any(|&(_, scheme)| scheme == Some(SamplingScheme::External))
}

/// The effective load scheme of each phase, the simulation inheriting the
/// training one when it declares none; `None` where the configuration does not
/// resolve, which the configuration rules report.
fn phase_load_schemes(data: &ParsedData) -> [(&'static str, Option<SamplingScheme>); 2] {
    let config_path = Path::new("config.json");
    [
        (
            "training",
            data.config
                .training_scenario_source(config_path)
                .ok()
                .map(|source| source.load_scheme),
        ),
        (
            "simulation",
            data.config
                .simulation_scenario_source(config_path)
                .ok()
                .map(|source| source.load_scheme),
        ),
    ]
}

fn warn_rows_outside_study(
    data: &ParsedData,
    resolver: &StageIdResolver,
    ctx: &mut ValidationContext,
) {
    for row in &data.load_series {
        warn_outside_study(
            LOAD_SERIES_FILE,
            row.load_id.0,
            row.stage_id,
            "",
            resolver,
            ctx,
        );
    }
    for row in &data.load_seasonal_stats {
        warn_outside_study(
            LOAD_STATS_FILE,
            row.load_id.0,
            row.stage_id,
            "",
            resolver,
            ctx,
        );
    }
    for entry in &data.load_factors {
        warn_outside_study(
            LOAD_BLOCK_FACTORS_FILE,
            entry.load_id.0,
            entry.stage_id,
            "",
            resolver,
            ctx,
        );
    }
    for row in &data.external_load_scenarios {
        warn_outside_study(
            EXTERNAL_LOAD_FILE,
            row.load_id.0,
            row.stage_id,
            format_args!(", scenario_id={}", row.scenario_id),
            resolver,
            ctx,
        );
    }
}

fn warn_outside_study(
    file: &str,
    load: i32,
    stage: i32,
    key_tail: impl Display,
    resolver: &StageIdResolver,
    ctx: &mut ValidationContext,
) {
    if resolver.resolve(stage).is_some() {
        return;
    }
    let key = format!("load_id={load}, stage_id={stage}{key_tail}");
    let message = format!("{file}: row ({key}) names stage {stage}, which is not a study stage");
    ctx.emit(
        &rules::SEMANTIC_LOAD_ROW_OUTSIDE_STUDY,
        file,
        Some(key),
        message,
    );
}

fn warn_negative_external_values(data: &ParsedData, ctx: &mut ValidationContext) {
    for row in data
        .external_load_scenarios
        .iter()
        .filter(|r| r.value_mw < 0.0)
    {
        let key = format!(
            "stage_id={}, scenario_id={}, load_id={}",
            row.stage_id, row.scenario_id, row.load_id.0
        );
        let message = format!(
            "{EXTERNAL_LOAD_FILE}: row ({key}) has value_mw = {}, which is negative",
            row.value_mw
        );
        ctx.emit(
            &rules::SEMANTIC_EXTERNAL_LOAD_NEGATIVE,
            EXTERNAL_LOAD_FILE,
            Some(key),
            message,
        );
    }
}

/// A block the profile omits weighs in at factor 1.
fn warn_profile_mean_not_one(data: &ParsedData, ctx: &mut ValidationContext) {
    let study_stages: HashMap<i32, &Stage> = data
        .stages
        .stages
        .iter()
        .filter(|s| s.id >= 0)
        .map(|s| (s.id, s))
        .collect();

    for entry in &data.load_factors {
        let Some(stage) = study_stages.get(&entry.stage_id) else {
            continue;
        };
        let total_hours = stage.total_hours();
        if !(total_hours.is_finite() && total_hours > 0.0) {
            continue;
        }
        let weighted: f64 = stage
            .blocks
            .iter()
            .map(|block| {
                let factor = entry
                    .block_factors
                    .iter()
                    .find(|bf| usize::try_from(bf.block_id).ok() == Some(block.index))
                    .map_or(1.0, |bf| bf.factor);
                factor * block.duration_hours
            })
            .sum();
        let mean = weighted / total_hours;
        if (mean - 1.0).abs() > PROFILE_MEAN_TOLERANCE {
            let file = LOAD_BLOCK_FACTORS_FILE;
            let key = format!("load_id={}, stage_id={}", entry.load_id.0, entry.stage_id);
            ctx.emit(
                &rules::SEMANTIC_LOAD_PROFILE_MEAN_NOT_ONE,
                file,
                Some(key.clone()),
                format!(
                    "{file}: profile ({key}) has a duration-weighted mean of {mean}, which \
                     differs from 1 by more than {PROFILE_MEAN_TOLERANCE}; it is used as given"
                ),
            );
        }
    }
}

/// The ids of the loads each per-load source names.
struct LoadSources {
    series: BTreeSet<i32>,
    model: BTreeSet<i32>,
    /// Loads whose seasonal model has `std_mw = 0` at every stage it covers.
    zero_deviation_model: BTreeSet<i32>,
    external: BTreeSet<i32>,
}

impl LoadSources {
    fn of(data: &ParsedData) -> Self {
        let model: BTreeSet<i32> = data
            .load_seasonal_stats
            .iter()
            .map(|r| r.load_id.0)
            .collect();
        let deviating: BTreeSet<i32> = data
            .load_seasonal_stats
            .iter()
            .filter(|r| r.std_mw != 0.0)
            .map(|r| r.load_id.0)
            .collect();
        Self {
            series: data.load_series.iter().map(|r| r.load_id.0).collect(),
            zero_deviation_model: model.difference(&deviating).copied().collect(),
            model,
            external: data
                .external_load_scenarios
                .iter()
                .map(|r| r.load_id.0)
                .collect(),
        }
    }
}

/// Each load of `system/loads.json` (or of the synthesized set) has exactly
/// one declaration: a series, a seasonal model, or, where every phase draws
/// loads from it, the external file. A model alongside the external file stays
/// accepted while some phase samples from the model.
fn check_single_declaration(data: &ParsedData, ctx: &mut ValidationContext) {
    let sources = LoadSources::of(data);
    let schemes = phase_load_schemes(data);
    let every_phase_external = schemes
        .iter()
        .all(|&(_, scheme)| scheme == Some(SamplingScheme::External));
    let model_phases: Vec<&str> = schemes
        .iter()
        .filter(|&&(_, scheme)| scheme.is_some_and(|s| s != SamplingScheme::External))
        .map(|&(phase, _)| phase)
        .collect();
    // An unresolved configuration is reported by the configuration rules.
    let unserved_phases = if schemes.iter().all(|(_, scheme)| scheme.is_some()) {
        describe_phases(&model_phases)
    } else {
        None
    };

    for load in data.loads.iter().map(|l| l.id.0) {
        let in_series = sources.series.contains(&load);
        let in_model = sources.model.contains(&load);
        let in_external = sources.external.contains(&load);

        if in_series && (in_model || in_external) {
            emit_declared_twice(load, in_model, in_external, ctx);
        } else if !(in_series || in_model || in_external) {
            ctx.emit(
                &rules::SEMANTIC_LOAD_UNDECLARED,
                LOADS_FILE,
                Some(format!("load_id={load}")),
                format!(
                    "{LOADS_FILE}: load {load} has no declaration: it has no row in \
                     {LOAD_SERIES_FILE}, {LOAD_STATS_FILE} or {EXTERNAL_LOAD_FILE}"
                ),
            );
        } else if !in_series
            && !in_model
            && let Some(phases) = &unserved_phases
        {
            ctx.emit(
                &rules::SEMANTIC_LOAD_UNDECLARED,
                EXTERNAL_LOAD_FILE,
                Some(format!("load_id={load}")),
                format!(
                    "{EXTERNAL_LOAD_FILE}: load {load} has no declaration for {phases} the \
                     external load scheme: it appears only in {EXTERNAL_LOAD_FILE}; declare it \
                     in {LOAD_SERIES_FILE} or {LOAD_STATS_FILE}"
                ),
            );
        }

        if in_model && !in_external && sources.zero_deviation_model.contains(&load) {
            ctx.emit(
                &rules::SEMANTIC_LOAD_MODEL_ZERO_DEVIATION,
                LOAD_STATS_FILE,
                Some(format!("load_id={load}")),
                format!(
                    "{LOAD_STATS_FILE}: load {load} has std_mw = 0 at every stage; declare its \
                     deterministic values in {LOAD_SERIES_FILE} instead"
                ),
            );
        }

        if in_model && every_phase_external {
            ctx.emit(
                &rules::SEMANTIC_LOAD_MODEL_UNUSED,
                LOAD_STATS_FILE,
                Some(format!("load_id={load}")),
                format!(
                    "{LOAD_STATS_FILE}: load {load} has a seasonal model, but every phase uses \
                     the external load scheme, so the model is not read"
                ),
            );
        }
    }
}

fn emit_declared_twice(load: i32, in_model: bool, in_external: bool, ctx: &mut ValidationContext) {
    let others: Vec<&str> = [
        (in_model, LOAD_STATS_FILE),
        (in_external, EXTERNAL_LOAD_FILE),
    ]
    .into_iter()
    .filter_map(|(present, file)| present.then_some(file))
    .collect();
    ctx.emit(
        &rules::SEMANTIC_LOAD_DECLARED_TWICE,
        LOAD_SERIES_FILE,
        Some(format!("load_id={load}")),
        format!(
            "{LOAD_SERIES_FILE}: load {load} is declared in more than one source: \
             {LOAD_SERIES_FILE} and {}",
            others.join(" and ")
        ),
    );
}

/// `the training phase, which does not use`, its plural, or `None`.
fn describe_phases(phases: &[&str]) -> Option<String> {
    match phases {
        [] => None,
        [phase] => Some(format!("the {phase} phase, which does not use")),
        _ => Some(format!(
            "the {} phases, which do not use",
            phases.join(" and ")
        )),
    }
}

#[cfg(test)]
#[allow(clippy::expect_used, clippy::panic)]
mod tests {
    use std::path::Path;
    use std::sync::Arc;

    use arrow::array::{Float64Array, Int32Array};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use tempfile::TempDir;

    use super::{check_format_rules, check_load_files};
    use crate::scenarios::load_block_factors::fixtures::make_load_block_factors_batch;
    use crate::test_support::{
        make_load_series_batch, make_minimal_case, make_stats_batch, write_file, write_parquet_at,
    };
    use crate::validation::rules::ValidationRule;
    use crate::validation::{
        ValidationContext, ValidationEntry, schema::validate_schema, structural::validate_structure,
    };

    const SERIES: &str = "system/load_series.parquet";
    const STATS: &str = "scenarios/load_seasonal_stats.parquet";
    const PROFILE: &str = "system/load_block_factors.parquet";
    const EXTERNAL: &str = "scenarios/external_load_scenarios.parquet";

    /// Two study stages of two unequal blocks each.
    const STAGES_JSON: &str = r#"{
        "policy_graph": {
            "type": "finite_horizon",
            "annual_discount_rate": 0.06,
            "transitions": [{ "source_id": 0, "target_id": 1, "probability": 1.0 }]
        },
        "stages": [
            {
                "id": 0,
                "start_date": "2024-01-01",
                "end_date": "2024-02-01",
                "blocks": [
                    { "id": 0, "name": "HEAVY", "hours": 300.0 },
                    { "id": 1, "name": "LIGHT", "hours": 444.0 }
                ],
                "num_openings": 2
            },
            {
                "id": 1,
                "start_date": "2024-02-01",
                "end_date": "2024-03-01",
                "blocks": [
                    { "id": 0, "name": "HEAVY", "hours": 336.0 },
                    { "id": 1, "name": "LIGHT", "hours": 336.0 }
                ],
                "num_openings": 2
            }
        ]
    }"#;

    const LOADS_JSON: &str = r#"{ "loads": [
        { "id": 1, "name": "LOAD_1", "bus_id": 1 },
        { "id": 2, "name": "LOAD_2", "bus_id": 1 }
    ] }"#;

    const EXTERNAL_LOAD_CONFIG_JSON: &str = r#"{
        "training": {
            "selection": {"method": "sampled", "forward_passes": 10},
            "stopping_rules": [{ "type": "iteration_limit", "limit": 100 }],
            "scenario_source": { "seed": 42, "load": { "scheme": "external" } }
        }
    }"#;

    const TRAINING_MODEL_SIMULATION_EXTERNAL_CONFIG_JSON: &str = r#"{
        "training": {
            "selection": {"method": "sampled", "forward_passes": 10},
            "stopping_rules": [{ "type": "iteration_limit", "limit": 100 }]
        },
        "simulation": {
            "scenario_source": { "seed": 42, "load": { "scheme": "external" } }
        }
    }"#;

    fn deck() -> TempDir {
        let dir = TempDir::new().expect("tempdir");
        make_minimal_case(&dir);
        write_file(dir.path(), "stages.json", STAGES_JSON);
        write_file(dir.path(), "system/loads.json", LOADS_JSON);
        dir
    }

    fn external_deck() -> TempDir {
        let dir = deck();
        write_file(dir.path(), "config.json", EXTERNAL_LOAD_CONFIG_JSON);
        dir
    }

    fn write_series(dir: &TempDir, rows: &[(i32, i32, f64)]) {
        let (loads, stages, values) = unzip3(rows);
        write_parquet_at(
            dir.path(),
            SERIES,
            &make_load_series_batch(&loads, &stages, &values),
        );
    }

    fn write_stats(dir: &TempDir, rows: &[(i32, i32, f64)]) {
        write_stats_with_std(dir, rows, &vec![1.0; rows.len()]);
    }

    fn write_stats_with_std(dir: &TempDir, rows: &[(i32, i32, f64)], stds: &[f64]) {
        let (loads, stages, means) = unzip3(rows);
        write_parquet_at(
            dir.path(),
            STATS,
            &make_stats_batch(
                "load_id", "mean_mw", "std_mw", &loads, &stages, &means, stds,
            ),
        );
    }

    fn write_profile(dir: &TempDir, rows: &[(i32, i32, i32, f64)]) {
        let loads: Vec<i32> = rows.iter().map(|r| r.0).collect();
        let stages: Vec<i32> = rows.iter().map(|r| r.1).collect();
        let blocks: Vec<i32> = rows.iter().map(|r| r.2).collect();
        let factors: Vec<f64> = rows.iter().map(|r| r.3).collect();
        write_parquet_at(
            dir.path(),
            PROFILE,
            &make_load_block_factors_batch(&loads, &stages, &blocks, &factors),
        );
    }

    /// Rows are `(stage_id, scenario_id, load_id, value_mw)`.
    fn write_external(dir: &TempDir, rows: &[(i32, i32, i32, f64)]) {
        let schema = Arc::new(Schema::new(vec![
            Field::new("stage_id", DataType::Int32, false),
            Field::new("scenario_id", DataType::Int32, false),
            Field::new("load_id", DataType::Int32, false),
            Field::new("value_mw", DataType::Float64, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.0).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.1).collect::<Vec<_>>(),
                )),
                Arc::new(Int32Array::from(
                    rows.iter().map(|r| r.2).collect::<Vec<_>>(),
                )),
                Arc::new(Float64Array::from(
                    rows.iter().map(|r| r.3).collect::<Vec<_>>(),
                )),
            ],
        )
        .expect("columns share one length");
        write_parquet_at(dir.path(), EXTERNAL, &batch);
    }

    /// Every (stage, scenario) pair of a two-scenario library for `load`.
    fn full_external(load: i32, value: f64) -> Vec<(i32, i32, i32, f64)> {
        vec![
            (0, 0, load, value),
            (0, 1, load, value),
            (1, 0, load, value),
            (1, 1, load, value),
        ]
    }

    fn unzip3(rows: &[(i32, i32, f64)]) -> (Vec<i32>, Vec<i32>, Vec<f64>) {
        (
            rows.iter().map(|r| r.0).collect(),
            rows.iter().map(|r| r.1).collect(),
            rows.iter().map(|r| r.2).collect(),
        )
    }

    /// Parses the deck through the structural and schema layers, which must
    /// pass, then runs the load-file format rules alone.
    fn run(dir: &TempDir) -> ValidationContext {
        run_with(dir.path(), check_format_rules)
    }

    /// As [`run`], with the single-declaration rules too.
    fn run_all(dir: &Path) -> ValidationContext {
        run_with(dir, check_load_files)
    }

    fn run_with(
        dir: &Path,
        rules: fn(&crate::validation::schema::ParsedData, &mut ValidationContext),
    ) -> ValidationContext {
        let mut parse_ctx = ValidationContext::new();
        let manifest = validate_structure(dir, &mut parse_ctx);
        let data = validate_schema(dir, &manifest, &mut parse_ctx)
            .unwrap_or_else(|| panic!("deck does not parse: {:?}", parse_ctx.errors()));
        assert!(
            !parse_ctx.has_errors(),
            "deck must parse cleanly: {:?}",
            parse_ctx.errors()
        );
        let mut ctx = ValidationContext::new();
        rules(&data, &mut ctx);
        ctx
    }

    /// The one entry of `entries`, carrying `rule`'s severity and kind, the
    /// file in both its path and its message, and every `fragments` piece.
    fn assert_single(
        entries: &[&ValidationEntry],
        rule: &ValidationRule,
        file: &str,
        fragments: &[&str],
    ) {
        assert_eq!(
            entries.len(),
            1,
            "expected one {} entry: {entries:#?}",
            rule.id
        );
        let entry = entries[0];
        assert_eq!(entry.severity, rule.severity, "{}: {entry:?}", rule.id);
        assert_eq!(entry.kind, rule.kind, "{}: {entry:?}", rule.id);
        assert_eq!(entry.file, Path::new(file), "{}: {entry:?}", rule.id);
        assert!(entry.message.contains(file), "{}: {entry:?}", rule.id);
        for fragment in fragments {
            assert!(
                entry.message.contains(fragment),
                "{}: message lacks '{fragment}': {entry:?}",
                rule.id
            );
        }
    }

    mod errors {
        use std::path::Path;

        use super::{
            EXTERNAL, PROFILE, SERIES, STATS, assert_single, deck, external_deck, full_external,
            run, write_external, write_profile, write_series, write_stats,
        };
        use crate::validation::rules::{
            SCHEMA_FILE_NONCONFORMING, SEMANTIC_LOAD_FILE_DUPLICATE_KEY,
            SEMANTIC_LOAD_STAGE_COVERAGE, SEMANTIC_LOAD_VALUE_NEGATIVE,
        };
        use crate::validation::{
            ValidationContext, schema::validate_schema, structural::validate_structure,
        };

        #[test]
        fn a_repeated_series_key_is_a_duplicate() {
            let dir = deck();
            write_series(&dir, &[(1, 0, 10.0), (1, 0, 11.0), (1, 1, 12.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_FILE_DUPLICATE_KEY,
                SERIES,
                &["load_id=1, stage_id=0", "appears 2 times"],
            );
        }

        #[test]
        fn a_repeated_stats_key_is_a_duplicate() {
            let dir = deck();
            write_stats(&dir, &[(1, 0, 10.0), (1, 1, 11.0), (1, 1, 12.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_FILE_DUPLICATE_KEY,
                STATS,
                &["load_id=1, stage_id=1", "appears 2 times"],
            );
        }

        #[test]
        fn a_repeated_profile_key_is_a_duplicate() {
            let dir = deck();
            write_profile(&dir, &[(1, 0, 0, 1.0), (1, 0, 0, 1.0), (1, 0, 1, 1.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_FILE_DUPLICATE_KEY,
                PROFILE,
                &["load_id=1, stage_id=0, block_id=0", "appears 2 times"],
            );
        }

        #[test]
        fn a_repeated_external_key_is_refused_by_its_parser() {
            let dir = external_deck();
            let mut rows = full_external(1, 10.0);
            rows.push((1, 0, 1, 10.0));
            write_external(&dir, &rows);
            let mut ctx = ValidationContext::new();
            let manifest = validate_structure(dir.path(), &mut ctx);
            assert!(validate_schema(dir.path(), &manifest, &mut ctx).is_none());
            // schema.3 names the file in the entry's path, not in its message.
            let errors = ctx.errors();
            assert_eq!(errors.len(), 1, "{errors:#?}");
            let entry = errors[0];
            assert_eq!(entry.severity, SCHEMA_FILE_NONCONFORMING.severity);
            assert_eq!(entry.kind, SCHEMA_FILE_NONCONFORMING.kind);
            assert_eq!(entry.file, Path::new(EXTERNAL));
            assert!(
                entry
                    .message
                    .contains("duplicate row: stage_id=1, scenario_id=0, load_id=1"),
                "{entry:?}"
            );
        }

        #[test]
        fn a_negative_series_value_is_out_of_range() {
            let dir = deck();
            write_series(&dir, &[(1, 0, 10.0), (1, 1, -5.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_VALUE_NEGATIVE,
                SERIES,
                &["load_id=1, stage_id=1", "value_mw = -5"],
            );
        }

        #[test]
        fn a_negative_stats_mean_is_out_of_range() {
            let dir = deck();
            write_stats(&dir, &[(1, 0, -3.0), (1, 1, 10.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_VALUE_NEGATIVE,
                STATS,
                &["load_id=1, stage_id=0", "mean_mw = -3"],
            );
        }

        #[test]
        fn a_negative_profile_factor_is_out_of_range() {
            let dir = deck();
            write_profile(&dir, &[(1, 0, 0, -0.5), (1, 0, 1, 1.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_VALUE_NEGATIVE,
                PROFILE,
                &["load_id=1, stage_id=0, block_id=0", "factor = -0.5"],
            );
        }

        #[test]
        fn a_series_load_missing_a_study_stage_is_uncovered() {
            let dir = deck();
            write_series(&dir, &[(1, 0, 10.0), (1, 1, 10.0), (2, 0, 10.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_STAGE_COVERAGE,
                SERIES,
                &["load 2", "study stage 1"],
            );
        }

        #[test]
        fn a_stats_load_missing_a_study_stage_is_uncovered() {
            let dir = deck();
            write_stats(&dir, &[(1, 1, 10.0), (2, 0, 10.0), (2, 1, 10.0)]);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_STAGE_COVERAGE,
                STATS,
                &["load 1", "study stage 0"],
            );
        }

        #[test]
        fn an_external_load_missing_a_library_pair_is_uncovered() {
            let dir = external_deck();
            let mut rows = full_external(1, 10.0);
            rows.extend([(0, 0, 2, 10.0), (0, 1, 2, 10.0), (1, 0, 2, 10.0)]);
            write_external(&dir, &rows);
            assert_single(
                &run(&dir).errors(),
                &SEMANTIC_LOAD_STAGE_COVERAGE,
                EXTERNAL,
                &["load 2", "stage 1, scenario 1"],
            );
        }

        #[test]
        fn external_coverage_is_not_checked_when_no_phase_uses_the_file() {
            let dir = deck();
            let mut rows = full_external(1, 10.0);
            rows.push((0, 0, 2, 10.0));
            write_external(&dir, &rows);
            let ctx = run(&dir);
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
        }
    }

    mod warnings {
        use super::{
            EXTERNAL, PROFILE, SERIES, assert_single, deck, external_deck, full_external, run,
            write_external, write_profile, write_series,
        };
        use crate::validation::rules::{
            SEMANTIC_EXTERNAL_LOAD_NEGATIVE, SEMANTIC_LOAD_PROFILE_MEAN_NOT_ONE,
            SEMANTIC_LOAD_ROW_OUTSIDE_STUDY,
        };

        #[test]
        fn a_series_row_outside_the_study_warns() {
            let dir = deck();
            write_series(&dir, &[(1, 0, 10.0), (1, 1, 10.0), (1, 7, 10.0)]);
            let ctx = run(&dir);
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert_single(
                &ctx.warnings(),
                &SEMANTIC_LOAD_ROW_OUTSIDE_STUDY,
                SERIES,
                &["load_id=1, stage_id=7", "not a study stage"],
            );
        }

        #[test]
        fn a_negative_external_value_warns() {
            let dir = external_deck();
            let mut rows = full_external(1, 10.0);
            rows[2].3 = -4.0;
            write_external(&dir, &rows);
            let ctx = run(&dir);
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert_single(
                &ctx.warnings(),
                &SEMANTIC_EXTERNAL_LOAD_NEGATIVE,
                EXTERNAL,
                &["stage_id=1, scenario_id=0, load_id=1", "value_mw = -4"],
            );
        }

        #[test]
        fn a_profile_with_a_weighted_mean_of_nine_tenths_warns() {
            let dir = deck();
            write_profile(&dir, &[(1, 0, 0, 0.9), (1, 0, 1, 0.9)]);
            let ctx = run(&dir);
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert_single(
                &ctx.warnings(),
                &SEMANTIC_LOAD_PROFILE_MEAN_NOT_ONE,
                PROFILE,
                &["load_id=1, stage_id=0", "used as given"],
            );
        }

        #[test]
        fn a_profile_weighted_by_block_hours_reaches_one() {
            let dir = deck();
            // 300 h at 1.37 and 444 h at 0.75 weigh to exactly 1; an unweighted
            // mean of 1.06 would warn.
            write_profile(&dir, &[(1, 0, 0, 1.37), (1, 0, 1, 0.75)]);
            let ctx = run(&dir);
            assert!(ctx.warnings().is_empty(), "{:#?}", ctx.warnings());
        }

        #[test]
        fn a_block_the_profile_omits_counts_at_factor_one() {
            let dir = deck();
            write_profile(&dir, &[(1, 1, 0, 0.8)]);
            let ctx = run(&dir);
            assert_single(
                &ctx.warnings(),
                &SEMANTIC_LOAD_PROFILE_MEAN_NOT_ONE,
                PROFILE,
                &["load_id=1, stage_id=1", "mean of 0.8999"],
            );
        }

        #[test]
        fn a_profile_within_the_tolerance_does_not_warn() {
            let dir = deck();
            write_profile(&dir, &[(1, 0, 0, 1.0 + 5e-5), (1, 0, 1, 1.0 + 5e-5)]);
            let ctx = run(&dir);
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert!(ctx.warnings().is_empty(), "{:#?}", ctx.warnings());
        }
    }

    mod single_declaration {
        use super::{
            EXTERNAL, EXTERNAL_LOAD_CONFIG_JSON, SERIES, STATS, assert_single, deck, full_external,
            run_all, write_external, write_series, write_stats,
        };
        use crate::test_support::write_file;
        use crate::validation::rules::{SEMANTIC_LOAD_DECLARED_TWICE, SEMANTIC_LOAD_UNDECLARED};

        const THREE_LOADS_JSON: &str = r#"{ "loads": [
            { "id": 1, "name": "LOAD_1", "bus_id": 1 },
            { "id": 2, "name": "LOAD_2", "bus_id": 1 },
            { "id": 3, "name": "LOAD_3", "bus_id": 1 }
        ] }"#;

        #[test]
        fn a_load_with_a_series_and_another_source_or_none_is_refused() {
            let dir = deck();
            write_file(dir.path(), "system/loads.json", THREE_LOADS_JSON);
            write_series(
                &dir,
                &[(1, 0, 10.0), (1, 1, 10.0), (2, 0, 10.0), (2, 1, 10.0)],
            );
            write_stats(&dir, &[(1, 0, 10.0), (1, 1, 10.0)]);
            write_external(&dir, &full_external(2, 10.0));
            let ctx = run_all(dir.path());

            let errors = ctx.errors();
            assert_eq!(errors.len(), 3, "{errors:#?}");
            let twice: Vec<_> = errors
                .iter()
                .copied()
                .filter(|e| e.message.contains("load 1 "))
                .collect();
            assert_single(
                &twice,
                &SEMANTIC_LOAD_DECLARED_TWICE,
                SERIES,
                &["declared in more than one source", STATS],
            );
            let twice: Vec<_> = errors
                .iter()
                .copied()
                .filter(|e| e.message.contains("load 2 "))
                .collect();
            assert_single(
                &twice,
                &SEMANTIC_LOAD_DECLARED_TWICE,
                SERIES,
                &["declared in more than one source", EXTERNAL],
            );
            let none: Vec<_> = errors
                .iter()
                .copied()
                .filter(|e| e.message.contains("load 3 "))
                .collect();
            assert_single(
                &none,
                &SEMANTIC_LOAD_UNDECLARED,
                "system/loads.json",
                &["has no declaration"],
            );
            assert!(ctx.warnings().is_empty(), "{:#?}", ctx.warnings());
        }

        #[test]
        fn a_load_with_a_series_a_model_and_external_scenarios_is_one_entry() {
            let dir = deck();
            write_series(
                &dir,
                &[(1, 0, 10.0), (1, 1, 10.0), (2, 0, 10.0), (2, 1, 10.0)],
            );
            write_stats(&dir, &[(1, 0, 10.0), (1, 1, 10.0)]);
            write_external(&dir, &full_external(1, 10.0));
            assert_single(
                &run_all(dir.path()).errors(),
                &SEMANTIC_LOAD_DECLARED_TWICE,
                SERIES,
                &["load 1 ", STATS, EXTERNAL],
            );
        }

        #[test]
        fn an_external_only_load_under_in_sample_training_names_the_phase() {
            let dir = deck();
            write_series(&dir, &[(1, 0, 10.0), (1, 1, 10.0)]);
            write_external(&dir, &full_external(2, 10.0));
            let ctx = run_all(dir.path());
            assert_single(
                &ctx.errors(),
                &SEMANTIC_LOAD_UNDECLARED,
                EXTERNAL,
                &["load 2 ", "has no declaration", "training"],
            );
        }

        #[test]
        fn an_external_only_load_is_declared_when_every_phase_is_external() {
            let dir = deck();
            write_file(dir.path(), "config.json", EXTERNAL_LOAD_CONFIG_JSON);
            write_series(&dir, &[(1, 0, 10.0), (1, 1, 10.0)]);
            write_external(&dir, &full_external(2, 10.0));
            let ctx = run_all(dir.path());
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert!(ctx.warnings().is_empty(), "{:#?}", ctx.warnings());
        }
    }

    mod model_warnings {
        use std::path::Path;

        use super::{
            SERIES, STATS, TRAINING_MODEL_SIMULATION_EXTERNAL_CONFIG_JSON, assert_single, deck,
            external_deck, full_external, run_all, write_external, write_series, write_stats,
            write_stats_with_std,
        };
        use crate::test_support::write_file;
        use crate::validation::rules::{
            SEMANTIC_LOAD_MODEL_UNUSED, SEMANTIC_LOAD_MODEL_ZERO_DEVIATION,
        };

        #[test]
        fn a_zero_deviation_model_outside_the_external_file_warns() {
            let dir = deck();
            write_stats_with_std(&dir, &[(1, 0, 10.0), (1, 1, 10.0)], &[0.0, 0.0]);
            write_series(&dir, &[(2, 0, 10.0), (2, 1, 10.0)]);
            let ctx = run_all(dir.path());
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert_single(
                &ctx.warnings(),
                &SEMANTIC_LOAD_MODEL_ZERO_DEVIATION,
                STATS,
                &["load 1 ", "std_mw = 0", SERIES],
            );
        }

        #[test]
        fn a_model_with_deviation_at_one_stage_does_not_warn() {
            let dir = deck();
            write_stats_with_std(
                &dir,
                &[(1, 0, 10.0), (1, 1, 10.0), (2, 0, 10.0), (2, 1, 10.0)],
                &[0.0, 1.0, 0.0, 1.0],
            );
            let ctx = run_all(dir.path());
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert!(ctx.warnings().is_empty(), "{:#?}", ctx.warnings());
        }

        #[test]
        fn a_model_under_every_phase_external_warns() {
            let dir = external_deck();
            write_stats(&dir, &[(1, 0, 10.0), (1, 1, 10.0)]);
            let mut rows = full_external(1, 10.0);
            rows.extend(full_external(2, 10.0));
            write_external(&dir, &rows);
            let ctx = run_all(dir.path());
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert_single(
                &ctx.warnings(),
                &SEMANTIC_LOAD_MODEL_UNUSED,
                STATS,
                &["load 1 ", "external load scheme"],
            );
        }

        #[test]
        fn a_zero_deviation_model_in_the_external_file_does_not_point_at_the_series() {
            let dir = external_deck();
            write_stats_with_std(&dir, &[(1, 0, 10.0), (1, 1, 10.0)], &[0.0, 0.0]);
            let mut rows = full_external(1, 10.0);
            rows.extend(full_external(2, 10.0));
            write_external(&dir, &rows);
            let ctx = run_all(dir.path());
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert_single(
                &ctx.warnings(),
                &SEMANTIC_LOAD_MODEL_UNUSED,
                STATS,
                &["load 1 ", "external load scheme"],
            );
        }

        #[test]
        fn a_zero_deviation_model_read_by_training_and_in_the_external_file_does_not_warn() {
            let dir = deck();
            write_file(
                dir.path(),
                "config.json",
                TRAINING_MODEL_SIMULATION_EXTERNAL_CONFIG_JSON,
            );
            write_stats_with_std(&dir, &[(1, 0, 10.0), (1, 1, 10.0)], &[0.0, 0.0]);
            write_series(&dir, &[(2, 0, 10.0), (2, 1, 10.0)]);
            write_external(&dir, &full_external(1, 10.0));
            let ctx = run_all(dir.path());
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert!(ctx.warnings().is_empty(), "{:#?}", ctx.warnings());
        }

        #[test]
        fn the_stochastic_load_golden_is_clean() {
            let golden = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../novomodelo-sddp/tests/fixtures/stochastic_load_golden");
            let ctx = run_all(&golden);
            assert!(ctx.errors().is_empty(), "{:#?}", ctx.errors());
            assert!(ctx.warnings().is_empty(), "{:#?}", ctx.warnings());
        }
    }
}
