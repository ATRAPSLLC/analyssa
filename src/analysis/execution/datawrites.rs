//! The model of a routine that writes data but no code: what `getcwd`,
//! `fprintf` or `stat` may leave changed when it returns.
//!
//! Such a routine writes through the pointers it is handed, unless it only
//! reads what they point at, and writes data the program let escape: its own
//! state, a stream's buffer, `errno`. It writes no instruction, so every body
//! a run entered stays the code it was checked to be. What it writes through
//! a pointer is judged as any write is, so a buffer that held code changes
//! that code: `read(fd, buf, n)` into code is how a program loads code.

pub use crate::model::{ArgumentSet, DataWrites};
use crate::{
    analysis::execution::{ModelCall, StringUnit},
    target::Target,
};

impl DataWrites {
    /// Forgets what the routine may have written: through each argument it
    /// may write through ([`ModelCall::forget_through`]), and, unless it is
    /// [confined](Self::confined), the data the program let escape
    /// ([`ModelCall::forget_escaped_data`]) - where it may also end the
    /// lifetime of what it reaches, as `fclose` ends its stream's buffers. Its
    /// result is unknown.
    pub fn write<T: Target>(self, call: &mut ModelCall<'_, T>) {
        let variadic_written = self.format.is_none_or(|format| {
            let limit = call.access.string_limit();
            call.pointer(usize::from(format))
                .and_then(|pointer| call.read_string(pointer, StringUnit::Byte, limit))
                .is_none_or(|format| printf_writes(&format))
        });
        if variadic_written && self.format.is_some() && self.list.is_some() {
            call.clobber();
            return;
        }
        for index in 0..call.argument_count() {
            if self.read_only.contains(index)
                || self.kept.contains(index)
                || self
                    .format
                    .is_some_and(|format| index > usize::from(format) && !variadic_written)
            {
                continue;
            }
            call.forget_through(index, self.typed.contains(index));
        }
        if !self.confined {
            call.invalidate_lifetimes();
            call.forget_escaped_data();
        }
    }
}

/// Whether the `printf` format `format` writes through one of the arguments
/// after it: whether it names a `%n` conversion, in any length (`%hhn`,
/// `%ln`, `%zn`), with any flags, width, precision or argument position.
#[must_use]
pub fn printf_writes(format: &[u8]) -> bool {
    let mut bytes = format.iter().copied().peekable();
    while let Some(byte) = bytes.next() {
        if byte != b'%' {
            continue;
        }
        // Everything up to the conversion: an argument position (`2$`),
        // flags, width, precision and length, none of them a conversion.
        while bytes
            .next_if(|byte| {
                byte.is_ascii_digit()
                    || matches!(
                        byte,
                        b'$' | b'-'
                            | b'+'
                            | b' '
                            | b'#'
                            | b'\''
                            | b'I'
                            | b'*'
                            | b'.'
                            | b'h'
                            | b'l'
                            | b'L'
                            | b'q'
                            | b'j'
                            | b'z'
                            | b'Z'
                            | b't'
                    )
            })
            .is_some()
        {}
        if bytes.next() == Some(b'n') {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_an_n_conversion_writes() {
        for (format, writes) in [
            (b"%s: %d\n".as_slice(), false),
            (b"100%% done".as_slice(), false),
            (b"%n".as_slice(), true),
            (b"%hhn".as_slice(), true),
            (b"%2$-08.3lln".as_slice(), true),
            (b"%zn and %s".as_slice(), true),
            (b"%%n".as_slice(), false),
            (b"%m".as_slice(), false),
            (b"trailing %".as_slice(), false),
        ] {
            assert_eq!(
                printf_writes(format),
                writes,
                "{}",
                String::from_utf8_lossy(format)
            );
        }
    }

    #[test]
    fn arguments_past_the_sixty_fourth_are_never_members() {
        let set: ArgumentSet = [0, 3, 63, 64, 200].into_iter().collect();
        assert!(set.contains(0) && set.contains(3) && set.contains(63));
        assert!(!set.contains(1) && !set.contains(64) && !set.contains(200));
    }
}
