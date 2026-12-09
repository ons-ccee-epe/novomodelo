//! Tracing field formatter that hides the structured `code` and `arg.*` fields.
//!
//! Those fields identify a library warning and carry its translation arguments;
//! they are not message text, so the stock `name=value` rendering must not print them.

use std::fmt;

use tracing::field::{Field, Visit};
use tracing_subscriber::field::{MakeVisitor, VisitFmt, VisitOutput};
use tracing_subscriber::fmt::format::{DefaultVisitor, Writer};

pub(crate) struct LibraryFields;

pub(crate) struct LibraryVisitor<'a>(DefaultVisitor<'a>);

fn is_hidden(field: &Field) -> bool {
    let name = field.name();
    name == "code" || name.starts_with("arg.")
}

impl<'a> MakeVisitor<Writer<'a>> for LibraryFields {
    type Visitor = LibraryVisitor<'a>;

    fn make_visitor(&self, writer: Writer<'a>) -> Self::Visitor {
        LibraryVisitor(DefaultVisitor::new(writer, true))
    }
}

macro_rules! forward_unless_hidden {
    ($($method:ident($value:ty)),* $(,)?) => {$(
        fn $method(&mut self, field: &Field, value: $value) {
            if !is_hidden(field) {
                self.0.$method(field, value);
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

impl VisitOutput<fmt::Result> for LibraryVisitor<'_> {
    fn finish(self) -> fmt::Result {
        self.0.finish()
    }
}

impl VisitFmt for LibraryVisitor<'_> {
    fn writer(&mut self) -> &mut dyn fmt::Write {
        self.0.writer()
    }
}

#[cfg(test)]
mod tests {
    use std::io;
    use std::sync::{Arc, Mutex};

    use tracing::warn;
    use tracing_subscriber::fmt::format::{DefaultFields, FormatFields};

    use super::LibraryFields;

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
}
