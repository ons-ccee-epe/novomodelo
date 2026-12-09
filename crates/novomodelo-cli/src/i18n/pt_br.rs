//! Brazilian Portuguese terminal text; terminology follows
//! `novomodelo-docs/.claude/rules/glossario-traducao-ptbr.md`, section `Mensagens do terminal`.

use super::NumberText;
use super::en::En;

/// The Brazilian Portuguese locale.
#[cfg_attr(
    not(feature = "pt-br"),
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct PtBr;

impl NumberText for PtBr {
    fn num_sci(&self, v: f64) -> String {
        En.num_sci(v)
    }
}
