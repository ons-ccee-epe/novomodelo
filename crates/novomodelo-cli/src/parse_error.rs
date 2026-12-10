//! Re-renders clap's value parse errors through the locale catalog.

use std::fmt::Write as _;

use clap::builder::styling::Style;
use clap::builder::{StyledStr, Styles};
use clap::error::{ContextKind, ContextValue, Error, ErrorFormatter, ErrorKind};

use crate::i18n::{Active, ErrorText};

const TAB: &str = "  ";

/// Only [`exit`] applies it, after `render` has recognised the error, so the default is never printed.
struct CatalogFormatter;

impl ErrorFormatter for CatalogFormatter {
    fn format_error(error: &Error<Self>) -> StyledStr {
        render(error).unwrap_or_default()
    }
}

/// Exits like `clap::Error::exit`; a recognised value error prints in the locale, any other prints in clap's English.
pub(crate) fn exit(err: clap::Error) -> ! {
    if render(&err).is_some() {
        err.apply::<CatalogFormatter>().exit()
    }
    err.exit()
}

fn quoted(style: &Style, text: &str) -> String {
    format!("'{style}{text}{style:#}'")
}

fn string<F: ErrorFormatter>(err: &Error<F>, kind: ContextKind) -> Option<&str> {
    match err.get(kind)? {
        ContextValue::String(text) => Some(text),
        _ => None,
    }
}

/// `None` for any error that is not a value error carrying exactly the context this renders.
fn render<F: ErrorFormatter>(err: &Error<F>) -> Option<StyledStr> {
    let only_rendered = err.context().all(|(kind, _)| {
        matches!(
            kind,
            ContextKind::InvalidArg
                | ContextKind::InvalidValue
                | ContextKind::ValidValue
                | ContextKind::SuggestedValue
        )
    });
    if !only_rendered {
        return None;
    }
    let arg = string(err, ContextKind::InvalidArg)?;
    let value = string(err, ContextKind::InvalidValue)?;
    let styles = Styles::default();
    let (label, valid, invalid, literal) = (
        styles.get_error(),
        styles.get_valid(),
        styles.get_invalid(),
        styles.get_literal(),
    );

    let message = match err.kind() {
        ErrorKind::ValueValidation => {
            let (value, arg) = (quoted(invalid, value), quoted(literal, arg));
            match std::error::Error::source(err) {
                Some(detail) => Active.parse_value_validation(value, arg, detail),
                None => Active.parse_invalid_value(value, arg),
            }
        }
        ErrorKind::InvalidValue if value.is_empty() => {
            Active.parse_missing_value(quoted(invalid, arg))
        }
        ErrorKind::InvalidValue => {
            Active.parse_invalid_value(quoted(invalid, value), quoted(literal, arg))
        }
        _ => return None,
    };
    let similar = match err.get(ContextKind::SuggestedValue) {
        None => None,
        Some(ContextValue::String(value)) => Some(std::slice::from_ref(value)),
        Some(ContextValue::Strings(values)) => Some(values.as_slice()),
        Some(_) => return None,
    };

    let mut out = StyledStr::new();
    let _ = write!(out, "{label}{}{label:#} {message}", Active::ERROR_LABEL);
    if err.kind() == ErrorKind::InvalidValue
        && let Some(ContextValue::Strings(values)) = err.get(ContextKind::ValidValue)
        && !values.is_empty()
    {
        let list = values
            .iter()
            .map(|value| format!("{valid}{value}{valid:#}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = write!(out, "\n{TAB}{}", Active.parse_possible_values(list));
    }
    if let Some(values) = similar {
        let list = values
            .iter()
            .map(|value| quoted(valid, value))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = write!(
            out,
            "\n\n{TAB}{valid}{}{valid:#} {}",
            Active::PARSE_TIP_LABEL,
            Active.parse_similar_values(values.len(), list)
        );
    }
    let _ = write!(
        out,
        "\n\n{}\n",
        Active.parse_try_help(quoted(literal, "--help"))
    );
    Some(out)
}

#[cfg(test)]
mod tests {
    use clap::ColorChoice;
    use clap::error::{ContextKind, ContextValue, ErrorKind};

    use super::{CatalogFormatter, render};
    use crate::help;

    fn parse(color: ColorChoice, args: &[&str]) -> clap::Error {
        help::command()
            .color(color)
            .try_get_matches_from_mut(std::iter::once("novomodelo").chain(args.iter().copied()))
            .unwrap_err()
    }

    fn color_similar_values(values: ContextValue) -> clap::Error {
        let mut err = clap::Error::new(ErrorKind::InvalidValue).with_cmd(&help::command());
        err.insert(
            ContextKind::InvalidArg,
            ContextValue::String("--color <COLOR>".into()),
        );
        err.insert(ContextKind::InvalidValue, ContextValue::String("al".into()));
        err.insert(ContextKind::SuggestedValue, values);
        err
    }

    #[test]
    #[cfg_attr(feature = "pt-br", ignore = "compares against clap's English")]
    fn catalog_parse_errors_match_clap_in_english() {
        let argvs: [&[&str]; 4] = [
            &["run", "--threads", "0", "x"],
            &["--color", "bogus", "validate", "x"],
            &["--color", "alwys", "validate", "x"],
            &["run", "x", "--output"],
        ];
        for color in [ColorChoice::Auto, ColorChoice::Always] {
            for args in argvs {
                let clap_text = parse(color, args).render();
                let catalog_text = parse(color, args).apply::<CatalogFormatter>().render();
                assert_eq!(
                    catalog_text.to_string(),
                    clap_text.to_string(),
                    "{args:?} {color:?} plain"
                );
                assert_eq!(
                    catalog_text.ansi().to_string(),
                    clap_text.ansi().to_string(),
                    "{args:?} {color:?} ansi"
                );
            }
        }
    }

    #[test]
    #[cfg_attr(feature = "pt-br", ignore = "compares against clap's English")]
    fn catalog_plural_similar_values_match_clap_in_english() {
        let plural =
            || color_similar_values(ContextValue::Strings(vec!["always".into(), "auto".into()]));
        let clap_text = plural().render();
        let catalog_text = plural().apply::<CatalogFormatter>().render();
        assert_eq!(catalog_text.to_string(), clap_text.to_string());
        assert_eq!(
            catalog_text.ansi().to_string(),
            clap_text.ansi().to_string()
        );
    }

    #[test]
    fn unrendered_errors_fall_back_to_clap() {
        let mut with_usage = color_similar_values(ContextValue::String("always".into()));
        with_usage.insert(
            ContextKind::Usage,
            ContextValue::StyledStr("Usage: novomodelo".into()),
        );
        for err in [
            parse(ColorChoice::Auto, &["run", "--bogus", "x"]),
            color_similar_values(ContextValue::Bool(true)),
            with_usage,
        ] {
            assert!(render(&err).is_none(), "{:?}", err.kind());
        }
    }
}
