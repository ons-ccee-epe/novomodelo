//! Stderr event format that prints the localized WARN and ERROR labels.

use std::fmt;

use tracing::{Event, Level, Subscriber};
use tracing_subscriber::fmt::format::{Format, Full, Writer};
use tracing_subscriber::fmt::{FmtContext, FormatEvent, FormatFields};
use tracing_subscriber::registry::LookupSpan;

use crate::i18n::{Active as T, ErrorText};

/// Every format option goes on both inner formats in [`LevelLabels::new`]. The label is
/// written before delegating, so the level must be the first field of the `Full` format.
pub(crate) struct LevelLabels {
    stock: Format<Full, ()>,
    unlabelled: Format<Full, ()>,
}

impl LevelLabels {
    pub(crate) fn new() -> Self {
        let stock = Format::default().without_time().with_target(false);
        let unlabelled = stock.clone().with_level(false);
        Self { stock, unlabelled }
    }
}

impl<S, N> FormatEvent<S, N> for LevelLabels
where
    S: Subscriber + for<'a> LookupSpan<'a>,
    N: for<'a> FormatFields<'a> + 'static,
{
    fn format_event(
        &self,
        ctx: &FmtContext<'_, S, N>,
        mut writer: Writer<'_>,
        event: &Event<'_>,
    ) -> fmt::Result {
        let style = console::Style::new().force_styling(writer.has_ansi_escapes());
        let label = match *event.metadata().level() {
            Level::ERROR => style.red().apply_to(T::TRACING_ERROR_LABEL),
            Level::WARN => style.yellow().apply_to(T::TRACING_WARN_LABEL),
            _ => return self.stock.format_event(ctx, writer, event),
        };
        write!(writer, "{label} ")?;
        self.unlabelled.format_event(ctx, writer, event)
    }
}
