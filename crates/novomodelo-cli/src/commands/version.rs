//! `novomodelo version` subcommand.
//!
//! Prints the binary version, active solver backend, input Parquet codecs, and
//! build profile.

use novomodelo_io::INPUT_PARQUET_CODECS;

use crate::error::CliError;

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
    let mut lines = vec![
        format!("novomodelo   v{version}"),
        format!(
            "solver: {} {}",
            novomodelo_solver::active_solver_name(),
            novomodelo_solver::active_solver_version()
        ),
    ];
    if cfg!(feature = "mpi") {
        lines.push("comm:   mpi".to_string());
    } else {
        lines.push("comm:   local".to_string());
    }
    lines.push(format!("codecs: {}", INPUT_PARQUET_CODECS.join(", ")));
    lines.push(format!(
        "arch:   {}-{}",
        std::env::consts::ARCH,
        std::env::consts::OS
    ));
    if cfg!(debug_assertions) {
        lines.push("build:  debug".to_string());
    } else {
        lines.push("build:  release (lto=thin)".to_string());
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::{Rule, normalize};

    #[test]
    fn golden_version_lines() {
        let comm = if cfg!(feature = "mpi") {
            "comm:   mpi"
        } else {
            "comm:   local"
        };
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
                expected: comm.to_owned(),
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
