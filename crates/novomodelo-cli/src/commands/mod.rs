//! Subcommand implementations for the `novomodelo` binary.
//!
//! Each module pairs a clap-derived `Args` struct with an `execute` function.

use std::path::{Path, PathBuf};

pub(crate) mod broadcast;
pub(crate) mod graceful_stop;
pub mod init;
pub mod run;
pub mod schema;
pub(crate) mod shared_output;
pub mod statistics;
pub(crate) mod statistics_step;
pub mod validate;
pub mod version;

use crate::i18n::{Active as T, ErrorText};

pub(crate) fn parse_threads(value: &str) -> Result<u32, String> {
    let parsed: i64 = value.parse().map_err(|err| T.parse_integer_error(&err))?;
    u32::try_from(parsed)
        .ok()
        .filter(|&n| n >= 1)
        .ok_or_else(|| T.parse_out_of_range(parsed, 1, i64::from(u32::MAX)))
}

/// The one resolution of the output directory for `novomodelo run` (writes) and
/// `novomodelo validate` (reads policy): `output` verbatim, never canonicalised, else
/// `<case_dir>/output`.
pub(crate) fn resolve_output_dir(case_dir: &Path, output: Option<&Path>) -> PathBuf {
    output.map_or_else(|| case_dir.join("output"), Path::to_path_buf)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_output_dir_is_the_case_output_subdirectory() {
        assert_eq!(
            resolve_output_dir(Path::new("cases/a"), None),
            PathBuf::from("cases/a/output")
        );
    }

    #[test]
    fn explicit_output_dir_is_used_verbatim() {
        assert_eq!(
            resolve_output_dir(Path::new("cases/a"), Some(Path::new("rel_out"))),
            PathBuf::from("rel_out")
        );
    }
}
