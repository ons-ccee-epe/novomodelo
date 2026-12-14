//! Re-renders clap's parse errors through the locale catalog.

use std::fmt::Write as _;

use clap::builder::styling::Style;
use clap::builder::{StyledStr, Styles};
use clap::error::{ContextKind, ContextValue, Error, ErrorFormatter, ErrorKind};

use crate::i18n::{Active, ErrorText, HelpText};

const TAB: &str = "  ";

type MessageAndTips = (String, Vec<String>);

/// Only [`exit`] applies it, after `render` has recognised the error, so the default is never printed.
struct CatalogFormatter;

impl ErrorFormatter for CatalogFormatter {
    fn format_error(error: &Error<Self>) -> StyledStr {
        render(error).unwrap_or_default()
    }
}

/// Exits like `clap::Error::exit`; a recognised error prints in the locale, any other prints in clap's English.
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

fn only<F: ErrorFormatter>(err: &Error<F>, allowed: &[ContextKind]) -> Option<()> {
    err.context()
        .all(|(kind, _)| allowed.contains(&kind))
        .then_some(())
}

fn push_similar<F: ErrorFormatter>(
    err: &Error<F>,
    kind: ContextKind,
    valid: &Style,
    tips: &mut Vec<String>,
    text: impl FnOnce(usize, String) -> String,
) -> Option<()> {
    let values = match err.get(kind) {
        None => return Some(()),
        Some(ContextValue::String(value)) => std::slice::from_ref(value),
        Some(ContextValue::Strings(values)) if !values.is_empty() => values.as_slice(),
        Some(_) => return None,
    };
    let list = values
        .iter()
        .map(|value| quoted(valid, value))
        .collect::<Vec<_>>()
        .join(", ");
    tips.push(text(values.len(), list));
    Some(())
}

fn value_error<F: ErrorFormatter>(err: &Error<F>, styles: &Styles) -> Option<MessageAndTips> {
    only(
        err,
        &[
            ContextKind::InvalidArg,
            ContextKind::InvalidValue,
            ContextKind::ValidValue,
            ContextKind::SuggestedValue,
        ],
    )?;
    let (valid, invalid, literal) = (
        styles.get_valid(),
        styles.get_invalid(),
        styles.get_literal(),
    );
    let arg = string(err, ContextKind::InvalidArg)?;
    let value = string(err, ContextKind::InvalidValue)?;

    let mut message = match err.kind() {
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
    if err.kind() == ErrorKind::InvalidValue
        && let Some(ContextValue::Strings(values)) = err.get(ContextKind::ValidValue)
        && !values.is_empty()
    {
        let list = values
            .iter()
            .map(|value| format!("{valid}{value}{valid:#}"))
            .collect::<Vec<_>>()
            .join(", ");
        let _ = write!(message, "\n{TAB}{}", Active.parse_possible_values(list));
    }
    let mut tips = Vec::new();
    push_similar(
        err,
        ContextKind::SuggestedValue,
        valid,
        &mut tips,
        |count, list| Active.parse_similar_values(count, list),
    )?;
    Some((message, tips))
}

fn unknown_argument<F: ErrorFormatter>(err: &Error<F>, styles: &Styles) -> Option<MessageAndTips> {
    only(
        err,
        &[
            ContextKind::InvalidArg,
            ContextKind::SuggestedArg,
            ContextKind::Suggested,
            ContextKind::Usage,
        ],
    )?;
    let (valid, invalid) = (styles.get_valid(), styles.get_invalid());
    let arg = string(err, ContextKind::InvalidArg)?;
    let mut tips = Vec::new();
    push_similar(
        err,
        ContextKind::SuggestedArg,
        valid,
        &mut tips,
        |count, list| Active.parse_similar_arguments(count, list),
    )?;
    match err.get(ContextKind::Suggested) {
        None => {}
        Some(ContextValue::StyledStrs(suggestions)) => {
            for suggestion in suggestions {
                let plain = suggestion.to_string();
                if plain == format!("to pass '{arg}' as a value, use '-- {arg}'") {
                    tips.push(Active.parse_trailing_value_tip(
                        quoted(invalid, arg),
                        quoted(valid, &format!("-- {arg}")),
                    ));
                } else if plain
                    == format!("subcommand '{arg}' exists; to use it, remove the '--' before it")
                {
                    tips.push(
                        Active.parse_double_dash_tip(quoted(valid, arg), quoted(invalid, "--")),
                    );
                } else if let Some(inner) = plain
                    .strip_prefix('\'')
                    .and_then(|rest| rest.strip_suffix("' exists"))
                {
                    tips.push(Active.parse_subcommand_argument_tip(quoted(valid, inner)));
                } else {
                    return None;
                }
            }
        }
        Some(_) => return None,
    }
    Some((Active.parse_unknown_argument(quoted(invalid, arg)), tips))
}

fn invalid_subcommand<F: ErrorFormatter>(
    err: &Error<F>,
    styles: &Styles,
) -> Option<MessageAndTips> {
    only(
        err,
        &[
            ContextKind::InvalidSubcommand,
            ContextKind::SuggestedSubcommand,
            ContextKind::Suggested,
            ContextKind::Usage,
        ],
    )?;
    let name = string(err, ContextKind::InvalidSubcommand)?;
    let mut tips = Vec::new();
    push_similar(
        err,
        ContextKind::SuggestedSubcommand,
        styles.get_valid(),
        &mut tips,
        |count, list| Active.parse_similar_subcommands(count, list),
    )?;
    match err.get(ContextKind::Suggested) {
        None => {}
        Some(ContextValue::StyledStrs(suggestions)) if suggestions.is_empty() => {}
        Some(_) => return None,
    }
    Some((
        Active.parse_unknown_subcommand(quoted(styles.get_invalid(), name)),
        tips,
    ))
}

fn missing_required<F: ErrorFormatter>(err: &Error<F>, styles: &Styles) -> Option<MessageAndTips> {
    only(err, &[ContextKind::InvalidArg, ContextKind::Usage])?;
    let Some(ContextValue::Strings(args)) = err.get(ContextKind::InvalidArg) else {
        return None;
    };
    let valid = styles.get_valid();
    let mut message = Active::PARSE_MISSING_REQUIRED.to_owned();
    for arg in args {
        let _ = write!(message, "\n{TAB}{valid}{arg}{valid:#}");
    }
    Some((message, Vec::new()))
}

fn missing_subcommand<F: ErrorFormatter>(
    err: &Error<F>,
    styles: &Styles,
) -> Option<MessageAndTips> {
    only(
        err,
        &[
            ContextKind::InvalidSubcommand,
            ContextKind::ValidSubcommand,
            ContextKind::Usage,
        ],
    )?;
    let valid = styles.get_valid();
    let name = string(err, ContextKind::InvalidSubcommand)?;
    let mut message = Active.parse_missing_subcommand(quoted(styles.get_invalid(), name));
    match err.get(ContextKind::ValidSubcommand) {
        None => {}
        Some(ContextValue::Strings(names)) if !names.is_empty() => {
            let list = names
                .iter()
                .map(|name| format!("{valid}{name}{valid:#}"))
                .collect::<Vec<_>>()
                .join(", ");
            let _ = write!(message, "\n{TAB}{}", Active.parse_subcommand_values(list));
        }
        Some(_) => return None,
    }
    Some((message, Vec::new()))
}

fn too_many_values<F: ErrorFormatter>(err: &Error<F>, styles: &Styles) -> Option<MessageAndTips> {
    only(
        err,
        &[
            ContextKind::InvalidArg,
            ContextKind::InvalidValue,
            ContextKind::Usage,
        ],
    )?;
    let arg = string(err, ContextKind::InvalidArg)?;
    let value = string(err, ContextKind::InvalidValue)?;
    let message = Active.parse_unexpected_value(
        quoted(styles.get_invalid(), value),
        quoted(styles.get_literal(), arg),
    );
    Some((message, Vec::new()))
}

fn argument_conflict<F: ErrorFormatter>(err: &Error<F>, styles: &Styles) -> Option<MessageAndTips> {
    only(
        err,
        &[
            ContextKind::InvalidArg,
            ContextKind::PriorArg,
            ContextKind::Usage,
        ],
    )?;
    let invalid = styles.get_invalid();
    let arg = string(err, ContextKind::InvalidArg)?;
    let message = match err.get(ContextKind::PriorArg)? {
        ContextValue::String(prior) if arg == prior => {
            Active.parse_argument_repeated(quoted(invalid, arg))
        }
        ContextValue::String(prior) => {
            Active.parse_argument_conflict(quoted(invalid, arg), quoted(invalid, prior))
        }
        ContextValue::Strings(priors) if !priors.is_empty() => {
            let mut message = Active.parse_argument_conflicts(quoted(invalid, arg));
            for prior in priors {
                let _ = write!(message, "\n{TAB}{invalid}{prior}{invalid:#}");
            }
            message
        }
        _ => return None,
    };
    Some((message, Vec::new()))
}

/// clap bakes its styled English `Usage:` title into `ContextKind::Usage`; `None` when the usage does not start with it.
fn retitled(usage: &StyledStr) -> Option<String> {
    let styles = Styles::default();
    let title = styles.get_usage();
    let ansi = usage.ansi().to_string();
    let rest = ansi.strip_prefix(&format!("{title}Usage:{title:#} "))?;
    Some(format!(
        "{title}{}:{title:#} {rest}",
        <Active as HelpText>::USAGE_HEADING
    ))
}

/// `None` for any error whose kind or context this does not render.
fn render<F: ErrorFormatter>(err: &Error<F>) -> Option<StyledStr> {
    let styles = Styles::default();
    let (label, valid, literal) = (styles.get_error(), styles.get_valid(), styles.get_literal());
    let (message, tips) = match err.kind() {
        ErrorKind::ValueValidation | ErrorKind::InvalidValue => value_error(err, &styles)?,
        ErrorKind::UnknownArgument => unknown_argument(err, &styles)?,
        ErrorKind::InvalidSubcommand => invalid_subcommand(err, &styles)?,
        ErrorKind::MissingRequiredArgument => missing_required(err, &styles)?,
        ErrorKind::ArgumentConflict => argument_conflict(err, &styles)?,
        ErrorKind::MissingSubcommand => missing_subcommand(err, &styles)?,
        ErrorKind::TooManyValues => too_many_values(err, &styles)?,
        ErrorKind::InvalidUtf8 => {
            only(err, &[ContextKind::Usage])?;
            (Active::PARSE_INVALID_UTF8.to_owned(), Vec::new())
        }
        _ => return None,
    };
    let usage = match err.get(ContextKind::Usage) {
        None => None,
        Some(ContextValue::StyledStr(usage)) => Some(retitled(usage)?),
        Some(_) => return None,
    };

    let mut out = StyledStr::new();
    let _ = write!(out, "{label}{}{label:#} {message}", Active::ERROR_LABEL);
    if !tips.is_empty() {
        out.push_str("\n");
    }
    for tip in tips {
        let _ = write!(
            out,
            "\n{TAB}{valid}{}{valid:#} {tip}",
            Active::PARSE_TIP_LABEL
        );
    }
    if let Some(usage) = usage {
        let _ = write!(out, "\n\n{usage}");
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
    #[cfg(unix)]
    use std::ffi::OsStr;

    use clap::ColorChoice;
    use clap::builder::StyledStr;
    use clap::error::{ContextKind, ContextValue, ErrorKind};

    use super::{CatalogFormatter, render};
    use crate::help;

    fn parse(color: ColorChoice, args: &[&str]) -> clap::Error {
        help::command()
            .color(color)
            .try_get_matches_from_mut(std::iter::once("novomodelo").chain(args.iter().copied()))
            .unwrap_err()
    }

    #[cfg(unix)]
    fn parse_os(color: ColorChoice, args: &[&OsStr]) -> clap::Error {
        help::command()
            .color(color)
            .try_get_matches_from_mut(
                std::iter::once(OsStr::new("novomodelo")).chain(args.iter().copied()),
            )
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
        let argvs: [&[&str]; 17] = [
            &["run", "--threads", "0", "x"],
            &["--color", "bogus", "validate", "x"],
            &["--color", "alwys", "validate", "x"],
            &["run", "x", "--output"],
            &["run", "--bogus", "x"],
            &["run", "--outpt", "d", "x"],
            &["validate", "a", "b"],
            &["bogus"],
            &["valdate", "x"],
            &["init"],
            &["init", "--list", "--template", "a"],
            &["--color", "never", "--color", "always", "version"],
            &["--comm-backend", "x", "run", "a"],
            &["--", "run", "x"],
            &["--color", "never"],
            &["run", "--quiet=yes", "x"],
            &["init", "--list", "--template", "a", "x"],
        ];
        for color in [ColorChoice::Auto, ColorChoice::Always] {
            for args in argvs {
                let err = parse(color, args);
                assert!(render(&err).is_some(), "{args:?} rendered");
                let clap_text = parse(color, args).render();
                let catalog_text = err.apply::<CatalogFormatter>().render();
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

    #[cfg(unix)]
    #[test]
    #[cfg_attr(feature = "pt-br", ignore = "compares against clap's English")]
    fn catalog_invalid_utf8_matches_clap_in_english() {
        use std::os::unix::ffi::OsStrExt;

        let invalid = OsStr::from_bytes(&[0xff]);
        let args = [
            OsStr::new("init"),
            OsStr::new("x"),
            OsStr::new("--template"),
            invalid,
        ];
        for color in [ColorChoice::Auto, ColorChoice::Always] {
            let err = parse_os(color, &args);
            assert_eq!(err.kind(), ErrorKind::InvalidUtf8);
            assert!(render(&err).is_some(), "{color:?} rendered");
            let clap_text = parse_os(color, &args).render();
            let catalog_text = err.apply::<CatalogFormatter>().render();
            assert_eq!(
                catalog_text.to_string(),
                clap_text.to_string(),
                "{color:?} plain"
            );
            assert_eq!(
                catalog_text.ansi().to_string(),
                clap_text.ansi().to_string(),
                "{color:?} ansi"
            );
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
        let mut untitled_usage = parse(ColorChoice::Auto, &["bogus"]);
        untitled_usage.insert(
            ContextKind::Usage,
            ContextValue::StyledStr(StyledStr::from("Usage: novomodelo")),
        );
        let mut flag_prior = parse(ColorChoice::Auto, &["init", "--list", "--template", "a"]);
        flag_prior.insert(ContextKind::PriorArg, ContextValue::Bool(true));
        let mut suggested_arg = parse(ColorChoice::Auto, &["--color", "never"]);
        suggested_arg.insert(
            ContextKind::SuggestedArg,
            ContextValue::String("--help".into()),
        );
        let mut unknown_tip = parse(ColorChoice::Auto, &["run", "--bogus", "x"]);
        unknown_tip.insert(
            ContextKind::Suggested,
            ContextValue::StyledStrs(vec![StyledStr::from("some other tip")]),
        );
        for err in [
            unknown_tip,
            color_similar_values(ContextValue::Bool(true)),
            with_usage,
            untitled_usage,
            flag_prior,
            suggested_arg,
            clap::Error::new(ErrorKind::NoEquals).with_cmd(&help::command()),
            clap::Error::new(ErrorKind::TooFewValues).with_cmd(&help::command()),
            clap::Error::new(ErrorKind::WrongNumberOfValues).with_cmd(&help::command()),
        ] {
            assert!(render(&err).is_none(), "{:?}", err.kind());
        }
    }
}
