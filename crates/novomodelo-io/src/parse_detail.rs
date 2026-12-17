//! Typed payloads for input-parse failures.
//!
//! [`JsonSyntaxError`] keeps serde's classification, position, and detail text as
//! separate values so a renderer can localize the framing and print the detail
//! verbatim; its `Display` is identical to the underlying serde error's.

use std::fmt;

/// Classification of a JSON failure, one-to-one with serde's own.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JsonErrorCategory {
    /// The input is not syntactically valid JSON.
    Syntax,
    /// The input is valid JSON whose content does not match the expected shape.
    Data,
    /// The input ended before the value was complete.
    Eof,
    /// Reading or writing the stream failed.
    Io,
}

/// A 1-based line and column in a text input.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TextPosition {
    /// Line number, starting at 1.
    pub line: usize,
    /// Column number, starting at 1.
    pub column: usize,
}

/// A JSON failure with its classification, position, and serde's own detail text.
#[derive(Debug, Clone, PartialEq)]
pub struct JsonSyntaxError {
    category: JsonErrorCategory,
    position: Option<TextPosition>,
    detail: String,
}

impl JsonSyntaxError {
    /// Captures `error`'s category, position, and detail text.
    #[must_use]
    pub fn from_serde_json(error: &serde_json::Error) -> Self {
        use serde_json::error::Category;

        let category = match error.classify() {
            Category::Syntax => JsonErrorCategory::Syntax,
            Category::Data => JsonErrorCategory::Data,
            Category::Eof => JsonErrorCategory::Eof,
            Category::Io => JsonErrorCategory::Io,
        };
        let position = (error.line() > 0).then(|| TextPosition {
            line: error.line(),
            column: error.column(),
        });
        Self {
            category,
            position,
            detail: detail_of(error.to_string(), position),
        }
    }

    /// The serde classification of the failure.
    #[must_use]
    pub fn category(&self) -> JsonErrorCategory {
        self.category
    }

    /// Where the failure was detected; `None` when serde reports no position.
    #[must_use]
    pub fn position(&self) -> Option<TextPosition> {
        self.position
    }

    /// serde's message without the trailing ` at line L column C`.
    #[must_use]
    pub fn detail(&self) -> &str {
        &self.detail
    }
}

impl fmt::Display for JsonSyntaxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.detail)?;
        match self.position {
            Some(position) => f.write_str(&position_suffix(position)),
            None => Ok(()),
        }
    }
}

/// The reason an input or report could not be parsed or serialized.
#[derive(Debug, Clone, PartialEq)]
pub enum ParseDetail {
    /// A JSON input failed to parse.
    Json(JsonSyntaxError),
    /// A Parquet or Arrow reader's message, kept verbatim.
    Parquet(String),
    /// A report failed to serialize to JSON.
    ReportSerialization(JsonSyntaxError),
}

impl fmt::Display for ParseDetail {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(error) => fmt::Display::fmt(error, f),
            Self::Parquet(message) => f.write_str(message),
            Self::ReportSerialization(error) => write!(f, "JSON serialization failed: {error}"),
        }
    }
}

fn position_suffix(position: TextPosition) -> String {
    format!(" at line {} column {}", position.line, position.column)
}

fn detail_of(message: String, position: Option<TextPosition>) -> String {
    let Some(position) = position else {
        return message;
    };
    match message.strip_suffix(&position_suffix(position)) {
        Some(detail) => detail.to_owned(),
        None => message,
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    struct FailingReader;

    impl std::io::Read for FailingReader {
        fn read(&mut self, _buf: &mut [u8]) -> std::io::Result<usize> {
            Err(std::io::Error::other("disk gone"))
        }
    }

    fn parse_error<T: serde::de::DeserializeOwned + fmt::Debug>(input: &str) -> serde_json::Error {
        serde_json::from_str::<T>(input).unwrap_err()
    }

    fn io_error() -> serde_json::Error {
        serde_json::from_reader::<_, serde_json::Value>(FailingReader).unwrap_err()
    }

    #[test]
    fn display_is_serde_json_verbatim() {
        let error = parse_error::<serde_json::Value>(r#"{"a": }"#);
        let wrapped = JsonSyntaxError::from_serde_json(&error);
        assert_eq!(wrapped.to_string(), error.to_string());
        assert_eq!(wrapped.position().map(|p| p.line), Some(1));
    }

    #[test]
    fn category_follows_serde_classify() {
        let syntax = parse_error::<serde_json::Value>(r#"{"a": }"#);
        let data = parse_error::<u32>(r#""text""#);
        let eof = parse_error::<serde_json::Value>(r#"{"a": "#);
        let cases = [
            (syntax, JsonErrorCategory::Syntax),
            (data, JsonErrorCategory::Data),
            (eof, JsonErrorCategory::Eof),
            (io_error(), JsonErrorCategory::Io),
        ];
        for (error, expected) in cases {
            assert_eq!(
                JsonSyntaxError::from_serde_json(&error).category(),
                expected
            );
        }
    }

    #[test]
    fn position_is_absent_for_line_zero() {
        let error = io_error();
        assert_eq!(error.line(), 0);
        let wrapped = JsonSyntaxError::from_serde_json(&error);
        assert_eq!(wrapped.position(), None);
        assert_eq!(wrapped.detail(), error.to_string());
        assert_eq!(wrapped.to_string(), error.to_string());
    }

    #[test]
    fn detail_strips_the_position_suffix() {
        let error = parse_error::<serde_json::Value>(r#"{"a": "#);
        let wrapped = JsonSyntaxError::from_serde_json(&error);
        assert_eq!(wrapped.detail(), "EOF while parsing a value");
        assert_eq!(
            wrapped.position(),
            Some(TextPosition {
                line: error.line(),
                column: error.column(),
            })
        );
    }

    #[test]
    fn detail_keeps_the_whole_message_without_the_suffix() {
        let position = Some(TextPosition { line: 3, column: 4 });
        assert_eq!(detail_of("boom".to_owned(), position), "boom");
    }

    #[test]
    fn parse_detail_display_per_variant() {
        let error = parse_error::<serde_json::Value>(r#"{"a": }"#);
        let json = JsonSyntaxError::from_serde_json(&error);
        assert_eq!(
            ParseDetail::Json(json.clone()).to_string(),
            error.to_string()
        );
        assert_eq!(
            ParseDetail::Parquet("bad footer".to_owned()).to_string(),
            "bad footer"
        );
        assert_eq!(
            ParseDetail::ReportSerialization(json).to_string(),
            format!("JSON serialization failed: {error}")
        );
    }
}
