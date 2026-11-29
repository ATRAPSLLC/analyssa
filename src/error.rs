//! Error and result types used throughout the analyssa codebase.
//!
//! This module defines the primary error type [`struct@Error`], which wraps a
//! free-form message string. All analyssa APIs that can fail return
//! [`Result<T>`] (aliased from `std::result::Result<T, Error>`), keeping
//! the error surface minimal so hosts can wrap it in their own error enum
//! via `From<Error>`.
//!
//! # Errors
//!
//! Functions and methods in analyssa return [`Result`] when they can encounter
//! graph inconsistencies, SSA validation failures, or other unexpected
//! conditions during construction, rebuilding, or transformation passes.

use std::result;

use thiserror::Error;

use crate::interrupt::Interrupted;

/// Primary error type for analyssa operations.
///
/// Wraps a free-form message string describing the failure. This single
/// error type is used across all analyssa subsystems: graph algorithms, SSA
/// construction and rebuild, validation, and transformation passes.
///
/// Hosts that need to distinguish failure kinds can wrap this in their own
/// error enum via a `From<Error>` impl.
///
/// # Examples
///
/// ```rust
/// use analyssa::Error;
///
/// let err = Error::new("bad graph edge");
/// assert_eq!(err.to_string(), "bad graph edge");
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Error)]
#[error("{0}")]
pub struct Error(pub String);

impl Error {
    /// Constructs a new error with the given message.
    ///
    /// # Arguments
    ///
    /// * `msg` - Anything that implements `Into<String>` (typically a `&str`
    ///   or `String`) describing the failure.
    ///
    /// # Returns
    ///
    /// A new `Error` instance wrapping the message.
    pub fn new<S: Into<String>>(msg: S) -> Self {
        Self(msg.into())
    }
}

/// A run its interrupt stopped fails with the interruption's message
/// ([`Interrupted`]): the whole unit of work fails, and nothing it left half
/// done is kept.
impl From<Interrupted> for Error {
    fn from(interrupted: Interrupted) -> Self {
        Self(interrupted.to_string())
    }
}

/// Convenience alias for results from analyssa APIs.
///
/// Shorthand for `std::result::Result<T, Error>`. This is the standard
/// return type for fallible analyssa operations.
///
/// # Type Parameters
///
/// * `T` - The success type
/// * `E` - The error type (defaults to [`struct@Error`])
pub type Result<T, E = Error> = result::Result<T, E>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn new_preserves_message_for_display_and_debug() {
        let err = Error::new("bad graph edge");

        assert_eq!(err, Error("bad graph edge".to_string()));
        assert_eq!(err.to_string(), "bad graph edge");
        assert!(format!("{err:?}").contains("bad graph edge"));
    }

    #[test]
    fn aliases_have_expected_shapes() {
        let graph_err: Error = Error::new("missing node");
        let result: Result<()> = Err(graph_err.clone());

        assert_eq!(result, Err(graph_err));
    }
}
