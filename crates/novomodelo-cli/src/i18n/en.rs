//! English terminal text.

use super::NumberText;

/// The English locale.
#[cfg_attr(
    feature = "pt-br",
    allow(
        dead_code,
        reason = "inactive locale; compiled so a missing item fails the build"
    )
)]
pub struct En;

impl NumberText for En {
    fn num_sci(&self, v: f64) -> String {
        format!("{v:.5e}")
    }
}
