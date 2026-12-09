//! Terminal banner for the `novomodelo` CLI.
//!
//! Color output is gated on the resolved `--color` setting (the `console` crate's
//! global flag for the stream the banner writes to, set by `resolve_color`).

use console::{Term, TermTarget};

use crate::i18n::{Active as T, CommandText};

/// Render the three-line banner as a `String`.
pub(crate) fn render_banner_string(use_color: bool) -> String {
    let version = env!("CARGO_PKG_VERSION");
    let tagline = T::BANNER_TAGLINE;

    if use_color {
        let bar = "\x1b[38;5;172m\u{257a}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{257b}\x1b[0m";
        let dot = "\x1b[38;5;179m\u{25cf}\x1b[0m";
        let spark = "\x1b[38;5;214m\u{26a1}\x1b[0m";
        let novomodelo = format!("\x1b[1;38;5;253mNOVOMODELO v{version}\x1b[0m");
        let tagline = format!("\x1b[38;5;245m{tagline}\x1b[0m");
        format!(" {bar}{dot}\n {bar}{dot}{spark}  {novomodelo}\n {bar}{dot}   {tagline}\n")
    } else {
        let bar = "\u{257a}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{2501}\u{257b}";
        let dot = "\u{25cf}";
        let spark = "\u{26a1}";
        format!(" {bar}{dot}\n {bar}{dot}{spark}  NOVOMODELO v{version}\n {bar}{dot}   {tagline}\n")
    }
}

/// Write the three-line Novomodelo banner followed by an empty line to `out`.
pub fn print_banner(out: &Term) {
    let use_color = match out.target() {
        TermTarget::Stderr => console::colors_enabled_stderr(),
        _ => console::colors_enabled(),
    };
    let banner = render_banner_string(use_color);
    for line in banner.lines() {
        let _ = out.write_line(line);
    }
    let _ = out.write_line("");
}

#[cfg(test)]
mod tests {
    use console::Term;

    use super::{print_banner, render_banner_string};
    use crate::golden::{Rule, assert_golden, normalize};

    #[test]
    fn test_render_banner_colored_contains_ansi_escapes() {
        let banner = render_banner_string(true);
        assert!(banner.contains("\x1b[38;5;172m"));
        assert!(banner.contains("\x1b[0m"));
    }

    #[test]
    fn test_render_banner_plain_no_ansi_escapes() {
        let banner = render_banner_string(false);
        assert!(!banner.contains("\x1b["));
    }

    #[test]
    fn test_render_banner_contains_version() {
        let banner = render_banner_string(false);
        let idx = banner
            .find("NOVOMODELO v")
            .expect("banner must contain 'NOVOMODELO v'");
        let after = &banner[idx + "NOVOMODELO v".len()..];
        assert!(after.chars().next().is_some_and(|c| c.is_ascii_digit()));
    }

    #[test]
    fn test_render_banner_contains_unicode_busbars() {
        let banner = render_banner_string(false);
        assert!(banner.contains('\u{2501}'));
        assert!(banner.contains('\u{25cf}'));
    }

    #[test]
    fn golden_banner() {
        let text = format!(
            "# case: plain\n{}\n# case: colored\n{}",
            render_banner_string(false),
            render_banner_string(true)
        );
        let rules = [Rule::Substitute {
            expected: env!("CARGO_PKG_VERSION").to_owned(),
            placeholder: "<VERSION>",
        }];
        assert_golden("unit/banner.txt", &normalize(&text, &rules));
    }

    #[test]
    fn test_print_banner_does_not_panic() {
        print_banner(&Term::buffered_stderr());
    }
}
