//! `novomodelo version` subcommand.
//!
//! Prints the binary version, active solver backend, input Parquet codecs, and
//! build profile.

use novomodelo_io::INPUT_PARQUET_CODECS;

use crate::error::CliError;
use crate::i18n::{Active as T, CommandText};

/// Print version, solver, and build information to stdout.
///
/// # Errors
///
/// Currently infallible; the `Result` is kept for uniform subcommand dispatch.
#[allow(clippy::unnecessary_wraps)]
pub fn execute() -> Result<(), CliError> {
    for line in version_lines() {
        println!("{line}");
    }

    Ok(())
}

fn version_lines() -> Vec<String> {
    let version = env!("CARGO_PKG_VERSION");
    let comm = if cfg!(feature = "mpi") {
        "mpi"
    } else {
        "local"
    };
    let build = if cfg!(debug_assertions) {
        "debug"
    } else {
        "release (lto=thin)"
    };
    vec![
        format!("novomodelo   v{version}"),
        T.version_solver(
            novomodelo_solver::active_solver_name(),
            novomodelo_solver::active_solver_version(),
        ),
        T.version_comm(comm),
        T.version_codecs(INPUT_PARQUET_CODECS.join(", ")),
        T.version_arch(std::env::consts::ARCH, std::env::consts::OS),
        T.version_build(build),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::{Rule, normalize};
    use crate::i18n::{Active as T, CommandText};

    #[test]
    fn golden_version_lines() {
        let comm = format!(
            "{}{}",
            T::VERSION_COMM_LABEL,
            if cfg!(feature = "mpi") {
                "mpi"
            } else {
                "local"
            }
        );
        let build = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release (lto=thin)"
        };
        let rules = [
            Rule::Substitute {
                expected: env!("CARGO_PKG_VERSION").to_owned(),
                placeholder: "<VERSION>",
            },
            Rule::Substitute {
                expected: format!(
                    "{} {}",
                    novomodelo_solver::active_solver_name(),
                    novomodelo_solver::active_solver_version()
                ),
                placeholder: "<SOLVER>",
            },
            Rule::Substitute {
                expected: comm,
                placeholder: "<COMM>",
            },
            Rule::Substitute {
                expected: format!("{}-{}", std::env::consts::ARCH, std::env::consts::OS),
                placeholder: "<ARCH>",
            },
            Rule::Substitute {
                expected: build.to_owned(),
                placeholder: "<BUILD>",
            },
        ];
        let text = format!("# case: current-build\n{}\n", version_lines().join("\n"));
        crate::golden::assert_golden("unit/version-lines.txt", &normalize(&text, &rules));
    }
}
