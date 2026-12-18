//! Brazilian Portuguese terminal text; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

#![cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]

mod command;
mod error;
mod help;
pub(crate) mod library;
mod number;
mod progress;
mod summary;

/// The Brazilian Portuguese locale.
pub struct PtBr;

pub(super) fn plural<N: Copy + PartialEq + From<u8>, T>(n: N, one: T, many: T) -> T {
    if n == N::from(1) { one } else { many }
}
