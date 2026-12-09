//! Terminal text catalog: one trait per text area, implemented by [`en::En`] and [`pt_br::PtBr`].
//! Both locales always compile so a missing catalog item fails the build; the `pt-br` feature
//! selects which one the [`Active`] re-export names.

pub mod en;
pub mod pt_br;

/// Rendering of numbers in terminal text.
pub trait NumberText {
    /// Scientific notation with six significant digits.
    fn num_sci(&self, v: f64) -> String;
}

#[cfg(not(feature = "pt-br"))]
pub use en::En as Active;
#[cfg(feature = "pt-br")]
pub use pt_br::PtBr as Active;
