//! Tracing field formatter for coded library warnings.
//!
//! The `code` and `arg.*` fields identify a library warning and carry its translation
//! arguments; they are not message text, so they never print as `name=value`. When the
//! active locale has text for the code, that text replaces the event's message and the
//! plain fields whose value an `arg.` field repeats.

use std::fmt;

use tracing::field::{Field, Visit};
use tracing_subscriber::field::{RecordFields, VisitOutput};
use tracing_subscriber::fmt::format::{DefaultVisitor, FormatFields, Writer};

use crate::i18n::{Active as T, DiagnosticText, WarningValue};

pub(crate) struct LibraryFields;

impl<'w> FormatFields<'w> for LibraryFields {
    fn format_fields<R: RecordFields>(&self, writer: Writer<'w>, fields: R) -> fmt::Result {
        format_with(|code, args| T.library_warning(code, args), writer, &fields)
    }
}

fn format_with<R: RecordFields>(
    translate: impl FnOnce(&str, &[(&'static str, WarningValue)]) -> Option<String>,
    mut writer: Writer<'_>,
    fields: &R,
) -> fmt::Result {
    let mut captured = Captured::default();
    fields.record(&mut captured);
    let text = captured
        .code
        .and_then(|code| translate(&code, &captured.args));
    let mut visitor = match text {
        Some(text) => {
            writer.write_str(&text)?;
            let twinned = captured.args.iter().map(|(name, _)| *name).collect();
            LibraryVisitor::new(DefaultVisitor::new(writer, false), true, twinned)
        }
        None => LibraryVisitor::new(DefaultVisitor::new(writer, true), false, Vec::new()),
    };
    fields.record(&mut visitor);
    visitor.inner.finish()
}

#[derive(Default)]
struct Captured {
    code: Option<String>,
    args: Vec<(&'static str, WarningValue)>,
}

impl Captured {
    fn capture(&mut self, field: &Field, value: WarningValue) {
        if let Some(name) = field.name().strip_prefix("arg.") {
            self.args.push((name, value));
        } else if field.name() == "code"
            && let WarningValue::Text(code) = value
        {
            self.code = Some(code);
        }
    }
}

impl Visit for Captured {
    fn record_f64(&mut self, field: &Field, value: f64) {
        self.capture(field, WarningValue::Float(value));
    }

    fn record_i64(&mut self, field: &Field, value: i64) {
        self.capture(field, WarningValue::Int(value));
    }

    fn record_u64(&mut self, field: &Field, value: u64) {
        self.capture(field, WarningValue::UInt(value));
    }

    fn record_bool(&mut self, field: &Field, value: bool) {
        self.capture(field, WarningValue::Bool(value));
    }

    fn record_str(&mut self, field: &Field, value: &str) {
        self.capture(field, WarningValue::Text(value.to_owned()));
    }

    fn record_debug(&mut self, field: &Field, value: &dyn fmt::Debug) {
        self.capture(field, WarningValue::Text(format!("{value:?}")));
    }
}

struct LibraryVisitor<'a> {
    inner: DefaultVisitor<'a>,
    skip_message: bool,
    twinned: Vec<&'static str>,
}

impl<'a> LibraryVisitor<'a> {
    fn new(inner: DefaultVisitor<'a>, skip_message: bool, twinned: Vec<&'static str>) -> Self {
        Self {
            inner,
            skip_message,
            twinned,
        }
    }

    fn is_hidden(&self, field: &Field) -> bool {
        let name = field.name();
        name == "code"
            || name.starts_with("arg.")
            || (self.skip_message && name == "message")
            || self.twinned.contains(&name)
    }
}

macro_rules! forward_unless_hidden {
    ($($method:ident($value:ty)),* $(,)?) => {$(
        fn $method(&mut self, field: &Field, value: $value) {
            if !self.is_hidden(field) {
                self.inner.$method(field, value);
            }
        }
    )*};
}

impl Visit for LibraryVisitor<'_> {
    forward_unless_hidden! {
        record_f64(f64),
        record_i64(i64),
        record_u64(u64),
        record_i128(i128),
        record_u128(u128),
        record_bool(bool),
        record_str(&str),
        record_bytes(&[u8]),
        record_error(&(dyn std::error::Error + 'static)),
        record_debug(&dyn fmt::Debug),
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Mutex};
    use std::{fmt, io};

    use tracing::warn;
    use tracing_subscriber::field::RecordFields;
    use tracing_subscriber::fmt::format::{DefaultFields, FormatFields, Writer};

    use super::{LibraryFields, format_with};
    use crate::i18n::pt_br::PtBr;
    use crate::i18n::{DiagnosticText, WarningValue};

    type Translate = fn(&str, &[(&'static str, WarningValue)]) -> Option<String>;

    struct Stub(Translate);

    impl<'w> FormatFields<'w> for Stub {
        fn format_fields<R: RecordFields>(&self, writer: Writer<'w>, fields: R) -> fmt::Result {
            format_with(self.0, writer, &fields)
        }
    }

    #[derive(Clone, Default)]
    struct Captured(Arc<Mutex<Vec<u8>>>);

    impl io::Write for Captured {
        fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
            self.0.lock().unwrap().write(buf)
        }

        fn flush(&mut self) -> io::Result<()> {
            Ok(())
        }
    }

    fn render<N>(fields: N, emit: impl FnOnce()) -> String
    where
        N: for<'w> FormatFields<'w> + Send + Sync + 'static,
    {
        let captured = Captured::default();
        let sink = captured.clone();
        let subscriber = tracing_subscriber::fmt()
            .with_writer(move || sink.clone())
            .with_target(false)
            .without_time()
            .fmt_fields(fields)
            .finish();
        tracing::subscriber::with_default(subscriber, emit);
        String::from_utf8(captured.0.lock().unwrap().clone()).unwrap()
    }

    #[test]
    fn code_and_arg_fields_are_not_rendered() {
        let hidden = render(LibraryFields, || {
            warn!(code = "x", arg.n = 5, "cap reached");
        });
        let bare = render(DefaultFields::new(), || warn!("cap reached"));
        assert!(bare.contains("cap reached"));
        assert_eq!(hidden, bare);
    }

    #[test]
    fn ordinary_fields_are_kept_around_hidden_ones() {
        let stock = render(DefaultFields::new(), || warn!(hydro_id = 3, "cap reached"));
        let filtered = render(LibraryFields, || {
            warn!(code = "x", hydro_id = 3, arg.n = 5, "cap reached");
        });
        assert!(stock.contains("hydro_id"));
        assert_eq!(filtered, stock);
    }

    #[test]
    fn event_without_fields_is_unchanged() {
        let stock = render(DefaultFields::new(), || warn!("cap reached"));
        assert_eq!(render(LibraryFields, || warn!("cap reached")), stock);
    }

    #[test]
    fn coded_event_prints_the_catalog_text_then_the_visible_fields() {
        let translated = render(Stub(|_, _| Some("answer".to_owned())), || {
            warn!(code = "x", arg.n = 5, hydro_id = 3, "cap reached");
        });
        let stock = render(DefaultFields::new(), || warn!(hydro_id = 3, "answer"));
        assert!(stock.contains("hydro_id"));
        assert_eq!(translated, stock);
    }

    #[test]
    fn translated_event_hides_plain_fields_twinned_by_an_arg() {
        let translated = render(Stub(|_, _| Some("answer".to_owned())), || {
            warn!(code = "x", arg.n = 5, n = 5, hydro_id = 3, "cap reached");
        });
        let stock = render(DefaultFields::new(), || warn!(hydro_id = 3, "answer"));
        assert!(stock.contains("hydro_id"));
        assert_eq!(translated, stock);
    }

    #[test]
    fn untranslated_event_keeps_plain_fields_twinned_by_an_arg() {
        let unanswered = render(Stub(|_, _| None), || {
            warn!(code = "x", arg.n = 5, n = 5, hydro_id = 3, "cap reached");
        });
        let stock = render(DefaultFields::new(), || {
            warn!(n = 5, hydro_id = 3, "cap reached");
        });
        let without_n = render(DefaultFields::new(), || {
            warn!(hydro_id = 3, "cap reached");
        });
        assert_ne!(stock, without_n);
        assert_eq!(unanswered, stock);
    }

    #[test]
    fn pt_br_sentence_renders_every_value_a_hidden_plain_field_would_print() {
        let twinned: [(&str, &[&str]); 13] = [
            (
                "stochastic.sampling.external_library_fewer_scenarios_than_forward_passes",
                &["entity_class", "n_scenarios", "forward_passes"],
            ),
            (
                "stochastic.sampling.fewer_windows_than_forward_passes",
                &["n_windows", "forward_passes"],
            ),
            (
                "stochastic.sampling.historical_library_fewer_windows_than_forward_passes",
                &["n_windows", "forward_passes"],
            ),
            (
                "stochastic.tree.moment_matching_untouched_coordinates",
                &["coordinates", "stages"],
            ),
            (
                "stochastic.tree.moment_matching_copy_opening_count_mismatch",
                &["stages"],
            ),
            (
                "stochastic.tree.external_scenarios_below_branching_factor",
                &["stage_id"],
            ),
            (
                "stochastic.tree.historical_windows_below_branching_factor",
                &["stage_id"],
            ),
            (
                "stochastic.correlation.jacobi_not_converged",
                &["dim", "max_sweeps", "off_diagonal_norm"],
            ),
            (
                "stochastic.estimation.majority_negative_observations",
                &["hydro_id", "season", "negative_fraction"],
            ),
            (
                "stochastic.estimation.constant_series",
                &["hydro_id", "season", "value"],
            ),
            (
                "stochastic.estimation.near_zero_standardized_variance",
                &["hydro_id", "season", "series_std"],
            ),
            (
                "sddp.solve.stage_lp_hard_generic_constraints",
                &["stage", "scenario", "iteration", "constraints"],
            ),
            ("sddp.training.fused_terminal_slice_missing", &["node"]),
        ];
        for (code, names) in twinned {
            let (_, arg_names) = novomodelo_sddp::WARNING_CODES
                .iter()
                .chain(novomodelo_stochastic::WARNING_CODES)
                .find(|(exported, _)| *exported == code)
                .unwrap();
            let args: Vec<_> = arg_names
                .iter()
                .zip(90_001u64..)
                .map(|(name, value)| (*name, WarningValue::UInt(value)))
                .collect();
            let text = PtBr.library_warning(code, &args).unwrap();
            for name in names {
                let (_, value) = args.iter().find(|(arg, _)| arg == name).unwrap();
                assert!(
                    text.contains(&value.to_string()),
                    "{code}: the sentence omits `{name}`"
                );
            }
        }
    }

    #[test]
    fn coded_event_without_visible_fields_prints_only_the_catalog_text() {
        let translated = render(Stub(|_, _| Some("answer".to_owned())), || {
            warn!(code = "x", arg.n = 5, "cap reached");
        });
        let stock = render(DefaultFields::new(), || warn!("answer"));
        assert_eq!(translated, stock);
    }

    #[test]
    fn coded_event_without_catalog_text_keeps_the_stock_message() {
        let unanswered = render(Stub(|_, _| None), || {
            warn!(code = "x", arg.n = 5, hydro_id = 3, "cap reached");
        });
        let stock = render(DefaultFields::new(), || {
            warn!(hydro_id = 3, "cap reached");
        });
        assert_eq!(unanswered, stock);
    }

    #[test]
    fn uncoded_event_does_not_consult_the_catalog() {
        let uncoded = render(Stub(|_, _| Some("answer".to_owned())), || {
            warn!(hydro_id = 3, "cap reached");
        });
        let stock = render(DefaultFields::new(), || {
            warn!(hydro_id = 3, "cap reached");
        });
        assert_eq!(uncoded, stock);
    }

    #[test]
    fn catalog_receives_the_code_and_the_typed_arguments() {
        let echoed = render(Stub(|code, args| Some(format!("{code} {args:?}"))), || {
            warn!(
                code = "x",
                arg.count = 5u64,
                arg.delta = -2,
                arg.ratio = 0.5,
                arg.flag = true,
                arg.name = %"Itaipu",
                arg.ids = ?vec![1, 2],
                "cap reached"
            );
        });
        let expected = r#"x [("count", UInt(5)), ("delta", Int(-2)), ("ratio", Float(0.5)), ("flag", Bool(true)), ("name", Text("Itaipu")), ("ids", Text("[1, 2]"))]"#;
        let stock = render(DefaultFields::new(), || warn!("{expected}"));
        assert_eq!(echoed, stock);
    }
}
