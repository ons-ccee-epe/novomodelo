use clap::ValueEnum;

use crate::ColorWhen;
use crate::commands::run::CommBackendArg;
use crate::i18n::en::En;
use crate::i18n::pt_br::PtBr;
use crate::i18n::{CommandText, ErrorText, HelpText, ProgressText};

#[test]
fn pt_br_bar_finished_messages_agree_with_each_bar() {
    let training = PtBr.training_bar_finished(105.0, 106.0);
    assert!(training.ends_with("concluído"), "{training}");
    assert!(!training.contains("concluída"), "{training}");
    let simulation = PtBr::SIMULATION_BAR_DONE;
    assert!(simulation.contains("concluída"), "{simulation}");
    assert!(!simulation.contains("concluído"), "{simulation}");
}

#[test]
fn pt_br_rank_checked_artifacts_are_each_translated() {
    for (en, pt) in En::RANK_CHECKED_ARTIFACTS
        .iter()
        .zip(PtBr::RANK_CHECKED_ARTIFACTS)
    {
        assert_ne!(*en, pt, "{en}: the Portuguese name equals the English name");
    }
}

#[test]
fn progress_bar_labels_align_in_both_locales() {
    let bar_column = |template: &str| {
        let bar = template.find("{bar").expect("template has a bar");
        template[..bar].chars().count()
    };
    assert_eq!(
        bar_column(En::TRAINING_TEMPLATE),
        bar_column(En::SIMULATION_TEMPLATE)
    );
    assert_eq!(
        bar_column(PtBr::TRAINING_TEMPLATE),
        bar_column(PtBr::SIMULATION_TEMPLATE)
    );
}

#[test]
fn version_labels_align_in_both_locales() {
    for labels in [
        [
            En::VERSION_SOLVER_LABEL,
            En::VERSION_COMM_LABEL,
            En::VERSION_CODECS_LABEL,
            En::VERSION_ARCH_LABEL,
            En::VERSION_BUILD_LABEL,
        ],
        [
            PtBr::VERSION_SOLVER_LABEL,
            PtBr::VERSION_COMM_LABEL,
            PtBr::VERSION_CODECS_LABEL,
            PtBr::VERSION_ARCH_LABEL,
            PtBr::VERSION_BUILD_LABEL,
        ],
    ] {
        let widths = labels.map(|label| label.chars().count());
        assert!(
            widths.iter().all(|&w| w == widths[0]),
            "version labels {labels:?} have widths {widths:?}"
        );
    }
}

#[test]
fn pt_br_value_lists_name_every_value() {
    fn names<E: ValueEnum>() -> Vec<String> {
        E::value_variants()
            .iter()
            .filter_map(ValueEnum::to_possible_value)
            .map(|value| value.get_name().to_owned())
            .collect()
    }
    fn default_of(command: &clap::Command, id: &str) -> String {
        let arg = command
            .get_arguments()
            .find(|arg| arg.get_id() == id)
            .expect("the argument exists");
        arg.get_default_values()[0].to_string_lossy().into_owned()
    }

    let root = crate::help::command();
    let run = root.find_subcommand("run").expect("run subcommand");
    let export = root
        .find_subcommand("schema")
        .and_then(|schema| schema.find_subcommand("export"))
        .expect("schema export subcommand");
    let args = [
        (
            default_of(&root, "color"),
            names::<ColorWhen>(),
            PtBr::COLOR_HELP,
            PtBr::COLOR_LONG_HELP,
        ),
        (
            default_of(run, "comm_backend"),
            names::<CommBackendArg>(),
            PtBr::RUN_COMM_BACKEND_HELP,
            PtBr::RUN_COMM_BACKEND_LONG_HELP,
        ),
        (
            default_of(export, "output_dir"),
            Vec::new(),
            PtBr::SCHEMA_OUTPUT_DIR_HELP,
            PtBr::SCHEMA_OUTPUT_DIR_LONG_HELP,
        ),
    ];
    for (default, values, short, long) in args {
        let default_label = format!("[padrão: {default}]");
        assert!(
            short.contains(&default_label),
            "{short}: no {default_label}"
        );
        assert!(long.contains(&default_label), "{long}: no {default_label}");
        if values.is_empty() {
            continue;
        }
        let list = format!("[valores possíveis: {}]", values.join(", "));
        assert!(short.contains(&list), "{short}: no {list}");
        for value in &values {
            let line = format!("- {value}:");
            assert!(long.contains(&line), "{long}: no `{line}` line");
        }
    }
}
