//! Template registry for the `novomodelo init` subcommand.
//!
//! Provides a compile-time registry of embedded case templates. Each template
//! contains a named collection of files that reproduce a complete, runnable
//! case directory. All file bytes are embedded at compile time via
//! [`include_bytes!`], so the registry is entirely allocation-free.
//!
//! The build script (`build.rs`) copies the in-crate `templates/1dtoy/` files
//! into `OUT_DIR/templates/1dtoy/` so that `include_bytes!` works with `cargo
//! publish` (which only packages files within the crate directory). That
//! in-crate copy must stay byte-identical to the canonical `examples/1dtoy/`
//! at the workspace root, enforced by
//! `test_1dtoy_embedded_files_match_canonical_source` below.

use crate::i18n::{Active as T, CommandText};

/// A single file belonging to a template.
#[derive(Clone, Copy)]
pub(crate) struct TemplateFile {
    pub(crate) relative_path: &'static str,
    pub(crate) content: &'static [u8],
    pub(crate) description: &'static str,
}

/// A named collection of files that together form a runnable case directory.
#[derive(Clone, Copy)]
pub(crate) struct Template {
    pub(crate) name: &'static str,
    pub(crate) description: &'static str,
    pub(crate) files: &'static [TemplateFile],
}

static DTOY1_FILES: &[TemplateFile] = &[
    TemplateFile {
        relative_path: "config.json",
        content: include_bytes!(concat!(env!("OUT_DIR"), "/templates/1dtoy/config.json")),
        description: T::INIT_1DTOY_CONFIG_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "boundary_conditions.json",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/boundary_conditions.json"
        )),
        description: T::INIT_1DTOY_BOUNDARY_CONDITIONS_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "penalties.json",
        content: include_bytes!(concat!(env!("OUT_DIR"), "/templates/1dtoy/penalties.json")),
        description: T::INIT_1DTOY_PENALTIES_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "stages.json",
        content: include_bytes!(concat!(env!("OUT_DIR"), "/templates/1dtoy/stages.json")),
        description: T::INIT_1DTOY_STAGES_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "system/buses.json",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/system/buses.json"
        )),
        description: T::INIT_1DTOY_BUSES_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "system/hydros.json",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/system/hydros.json"
        )),
        description: T::INIT_1DTOY_HYDROS_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "system/hydro_production_models.json",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/system/hydro_production_models.json"
        )),
        description: T::INIT_1DTOY_HYDRO_PRODUCTION_MODELS_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "system/lines.json",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/system/lines.json"
        )),
        description: T::INIT_1DTOY_LINES_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "system/thermals.json",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/system/thermals.json"
        )),
        description: T::INIT_1DTOY_THERMALS_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "scenarios/inflow_seasonal_stats.parquet",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/scenarios/inflow_seasonal_stats.parquet"
        )),
        description: T::INIT_1DTOY_INFLOW_STATS_DESCRIPTION,
    },
    TemplateFile {
        relative_path: "scenarios/load_seasonal_stats.parquet",
        content: include_bytes!(concat!(
            env!("OUT_DIR"),
            "/templates/1dtoy/scenarios/load_seasonal_stats.parquet"
        )),
        description: T::INIT_1DTOY_LOAD_STATS_DESCRIPTION,
    },
];

static DTOY1_TEMPLATE: Template = Template {
    name: "1dtoy",
    description: T::INIT_1DTOY_DESCRIPTION,
    files: DTOY1_FILES,
};

static ALL_TEMPLATES: &[Template] = &[DTOY1_TEMPLATE];

/// Return all registered case templates.
///
/// The returned slice is ordered by registration order and is never empty.
pub(crate) fn available_templates() -> &'static [Template] {
    ALL_TEMPLATES
}

/// Look up a template by its short name (case-sensitive).
pub(crate) fn find_template(name: &str) -> Option<&'static Template> {
    ALL_TEMPLATES.iter().find(|t| t.name == name)
}

#[cfg(test)]
mod tests {
    use super::{available_templates, find_template};

    #[test]
    fn test_available_templates_contains_1dtoy() {
        let templates = available_templates();
        assert!(templates.iter().any(|t| t.name == "1dtoy"));
    }

    #[test]
    fn test_find_template_1dtoy_returns_some() {
        let template = find_template("1dtoy").unwrap();
        assert_eq!(template.name, "1dtoy");
        assert!(!template.description.is_empty());
    }

    #[test]
    fn test_find_template_unknown_returns_none() {
        assert!(find_template("nonexistent").is_none());
    }

    #[test]
    fn test_1dtoy_template_has_files() {
        let template = find_template("1dtoy").unwrap();
        assert_eq!(template.files.len(), 11);
    }

    #[test]
    fn test_1dtoy_files_have_descriptions() {
        let template = find_template("1dtoy").unwrap();
        for file in template.files {
            assert!(!file.description.is_empty());
        }
    }

    #[test]
    fn test_1dtoy_files_have_relative_paths() {
        let template = find_template("1dtoy").unwrap();
        for file in template.files {
            assert!(!file.relative_path.is_empty());
            assert!(!file.relative_path.starts_with('/'));
        }
    }

    #[test]
    fn test_1dtoy_embedded_files_match_canonical_source() {
        let template = find_template("1dtoy").unwrap();
        let source_root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../examples/1dtoy");

        for file in template.files {
            let path = format!("{source_root}/{}", file.relative_path);
            let on_disk = std::fs::read(&path)
                .expect("canonical examples/1dtoy source file must be readable");
            assert_eq!(
                file.content,
                on_disk.as_slice(),
                "embedded '{0}' must be byte-identical to its canonical source \
                 examples/1dtoy/{0} — build.rs embeds the \
                 crates/novomodelo-cli/templates/1dtoy/ copy, so both copies must stay in sync",
                file.relative_path,
            );
        }
    }
}
