//! Cross-locale checks of the terminal text catalog.

use std::fmt::Debug;
use std::fs;
use std::path::PathBuf;

use catalogue_items::catalogue_item_blocks;
use diagnostic_samples::diagnostic_sample_blocks;
use entity_and_warning_samples::entity_and_warning_sample_blocks;
use input_payload_samples::input_payload_sample_blocks;
use library_error_samples::library_error_sample_blocks;
use run_payload_samples::run_payload_sample_blocks;

mod catalogue_items;
mod cli_text;
mod diagnostic_samples;
mod differs;
mod entity_and_warning_samples;
mod entity_labels;
mod input_payload_samples;
mod library_error_samples;
mod library_warnings;
mod payload_text;
mod registries;
mod run_payload_samples;
mod sources;

struct Case {
    name: String,
    en: String,
    pt: String,
}

fn pt_br_sources() -> Vec<(String, String)> {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/i18n");
    let mut sources = Vec::new();
    let mut dirs = vec![root.join("pt_br")];
    while let Some(dir) = dirs.pop() {
        for entry in fs::read_dir(&dir).expect("the pt-BR catalogue directory is readable") {
            let path = entry.expect("a directory entry is readable").path();
            if path.is_dir() {
                dirs.push(path);
            } else if path.extension().is_some_and(|ext| ext == "rs") {
                let file = path
                    .strip_prefix(&root)
                    .expect("a path under src/i18n")
                    .to_string_lossy()
                    .into_owned();
                let source = fs::read_to_string(&path).expect("a catalogue file is readable");
                sources.push((file, source));
            }
        }
    }
    sources.sort();
    sources
}

const IDENTICAL_ALLOWED: &[(&str, &str)] = &[
    (
        "ParseDetail::Parquet",
        "Arrow and Parquet reader text is external and kept verbatim",
    ),
    ("num_sci", "both locales share the numeric format"),
    ("num_fixed", "both locales share the numeric format"),
    (
        "EXECUTION_BACKEND_LOCAL",
        "the backend name is the same word in both languages",
    ),
    (
        "execution_mpi",
        "runtime library and standard versions are verbatim identifiers",
    ),
    (
        "TRAINING_SERIAL_ALLREDUCE_LABEL",
        "MPI operation name, kept verbatim",
    ),
    (
        "output_write_duration",
        "number and unit only, no translatable word",
    ),
    (
        "EXECUTION_SOLVER_LABEL",
        "\"Solver\" is kept verbatim by the glossary",
    ),
    (
        "EXECUTION_BACKEND_LABEL",
        "\"Backend\" is kept verbatim by the glossary",
    ),
    (
        "EXECUTION_HOST_LABEL",
        "\"Host\" is spelled the same in Portuguese",
    ),
    (
        "EXECUTION_THREADS_LABEL",
        "\"Threads\" is spelled the same in Portuguese",
    ),
    (
        "EXECUTION_SLURM_LABEL",
        "\"SLURM\" is the scheduler name, kept verbatim",
    ),
    (
        "TRAINING_GAP_LABEL",
        "\"Gap\" is kept verbatim by the glossary",
    ),
    (
        "TRAINING_TIME_SPLIT_BACKWARD_PREFIX",
        "\"Backward\" is kept verbatim by the glossary",
    ),
    (
        "TRAINING_TIME_SPLIT_SERIAL_PREFIX",
        "\"Serial\" is spelled the same in Portuguese",
    ),
    (
        "execution_solver",
        "the Solver label plus verbatim solver name and version",
    ),
    (
        "execution_backend",
        "the Backend label plus a verbatim backend detail",
    ),
    ("execution_host", "the Host label plus a verbatim host name"),
    (
        "training_time_split_backward",
        "the Backward prefix plus verbatim durations",
    ),
    (
        "training_time_split_serial",
        "the Serial prefix plus verbatim durations",
    ),
    ("GAP_LABEL", "\"gap\" is kept verbatim by the glossary"),
    (
        "FWD_LABEL",
        "\"fwd\" abbreviates \"forward\", kept verbatim by the glossary",
    ),
    (
        "BWD_LABEL",
        "\"bwd\" abbreviates \"backward\", kept verbatim by the glossary",
    ),
    (
        "VERSION_SOLVER_LABEL",
        "\"solver\" is kept verbatim by the glossary",
    ),
    (
        "VERSION_CODECS_LABEL",
        "\"codecs\" is spelled the same in Portuguese",
    ),
    (
        "version_solver",
        "the solver label plus a verbatim solver name and version",
    ),
    (
        "version_codecs",
        "the codecs label plus a verbatim codec list",
    ),
    (
        "schema.FileConstraintViolated",
        "carries the library error's full text verbatim",
    ),
    (
        "SchemaPhaseIncomplete",
        "internal text, kept in English in every locale",
    ),
];

fn is_identical_allowed(name: &str) -> bool {
    IDENTICAL_ALLOWED
        .iter()
        .any(|(allowed, _)| *allowed == name)
}

fn date(year: i32, month: u32, day: u32) -> chrono::NaiveDate {
    chrono::NaiveDate::from_ymd_opt(year, month, day).expect("a valid date")
}

fn named_sample<R>(samples: Vec<(&'static str, R)>, name: &str) -> R {
    samples
        .into_iter()
        .find_map(|(sample, reason)| (sample == name).then_some(reason))
        .expect("the sample exists")
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn one_line(text: &str) -> String {
    text.replace('\n', "\\n")
}

fn assert_area_golden(rel: &str, blocks: &[(String, Vec<Case>)]) {
    let cases: Vec<(&str, Vec<String>)> = blocks
        .iter()
        .map(|(block, cases)| {
            let lines = cases
                .iter()
                .map(|case| {
                    let text = if cfg!(feature = "pt-br") {
                        &case.pt
                    } else {
                        &case.en
                    };
                    format!("{} = {}", case.name, one_line(text))
                })
                .collect();
            (block.as_str(), lines)
        })
        .collect();
    crate::golden::assert_golden(rel, &crate::golden::render_cases(&cases));
}

fn registry_cases<N: Into<String>, T>(
    samples: Vec<(N, T)>,
    en: impl Fn(&T) -> String,
    pt: impl Fn(&T) -> String,
) -> Vec<Case> {
    samples
        .into_iter()
        .map(|(name, value)| Case {
            name: name.into(),
            en: en(&value),
            pt: pt(&value),
        })
        .collect()
}

fn blocks_by_arm<N: Into<String>, T: Debug>(
    samples: Vec<(N, T)>,
    en: impl Fn(&T) -> String,
    pt: impl Fn(&T) -> String,
) -> Vec<(String, Vec<Case>)> {
    let mut arms: Vec<(String, Vec<(N, T)>)> = Vec::new();
    for (name, value) in samples {
        let arm: String = format!("{value:?}")
            .chars()
            .take_while(|c| c.is_ascii_alphanumeric() || *c == '_')
            .collect();
        match arms.iter_mut().find(|(known, _)| *known == arm) {
            Some((_, group)) => group.push((name, value)),
            None => arms.push((arm, vec![(name, value)])),
        }
    }
    arms.into_iter()
        .map(|(arm, group)| (arm, registry_cases(group, &en, &pt)))
        .collect()
}

type AreaBlocks = Vec<(&'static str, Vec<(String, Vec<Case>)>)>;

fn area_blocks() -> AreaBlocks {
    vec![
        ("catalogue-items", catalogue_item_blocks()),
        ("diagnostic-samples", diagnostic_sample_blocks()),
        (
            "entity-and-warning-samples",
            entity_and_warning_sample_blocks(),
        ),
        ("library-error-samples", library_error_sample_blocks()),
        ("input-payload-samples", input_payload_sample_blocks()),
        ("run-payload-samples", run_payload_sample_blocks()),
    ]
}

const VALIDATION_SAMPLES_KEPT_ENGLISH: &[(&str, &str)] = &[
    (
        "FphaFitting::InsufficientPoints",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
    (
        "FphaFitting::NonMonotonicVolume",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
    (
        "FphaFitting::NonMonotonicHeight",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
    (
        "FphaFitting::UncoveredFittingWindow",
        "input validation rejects it before fitting, so user input cannot reach it",
    ),
];
