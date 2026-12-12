//! Constant tables of array elements.
//!
//! [`ElementTable`] is the constant data an array is filled from: a Dalvik
//! `fill-array-data` payload, the initial bytes a CIL `InitializeArray` copies.

use std::{error::Error, fmt};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

use crate::{
    encoder::{ContentWriter, Emit},
    heap::HeapBytes,
    ir::content::ContentSink,
    target::Target,
};

/// A table of constant array elements, each `element_bytes` wide and stored
/// little-endian.
///
/// The width is 1, 2, 4 or 8 bytes and the table holds a whole number of
/// elements; [`ElementTable::new`] refuses anything else, so every table
/// states exactly the elements it holds.
///
/// # Examples
///
/// ```rust
/// use analyssa::ir::ElementTable;
///
/// let table = ElementTable::new(2, vec![1, 0, 0xff, 0xff]).expect("two 16-bit elements");
/// assert_eq!(table.len(), 2);
/// assert_eq!(table.elements().collect::<Vec<_>>(), vec![1, 0xffff]);
/// assert!(ElementTable::new(3, vec![0; 3]).is_err());
/// assert!(ElementTable::new(4, vec![0; 6]).is_err());
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(
    feature = "serde",
    derive(Serialize, Deserialize),
    serde(into = "(u8, Vec<u8>)", try_from = "(u8, Vec<u8>)")
)]
pub struct ElementTable {
    /// The width of one element in bytes: 1, 2, 4 or 8.
    element_bytes: u8,
    /// The elements, little-endian, back to back.
    bytes: Box<[u8]>,
}

impl HeapBytes for ElementTable {
    fn heap_bytes(&self) -> usize {
        let Self {
            element_bytes,
            bytes,
        } = self;
        element_bytes
            .heap_bytes()
            .saturating_add(bytes.heap_bytes())
    }
}

/// Why bytes are no [`ElementTable`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElementTableError {
    /// The element width is not 1, 2, 4 or 8 bytes.
    Width(u8),
    /// The bytes do not divide into whole elements: the byte count.
    Partial(usize),
}

impl fmt::Display for ElementTableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Width(width) => write!(f, "an element of {width} bytes"),
            Self::Partial(count) => write!(f, "{count} bytes are no whole number of elements"),
        }
    }
}

impl Error for ElementTableError {}

impl ElementTable {
    /// Creates a table of elements `element_bytes` wide from their
    /// little-endian bytes.
    ///
    /// # Arguments
    ///
    /// * `element_bytes` - The width of one element: 1, 2, 4 or 8.
    /// * `bytes` - The elements, back to back.
    ///
    /// # Errors
    ///
    /// [`ElementTableError::Width`] for another width, and
    /// [`ElementTableError::Partial`] when the bytes end inside an element.
    pub fn new(element_bytes: u8, bytes: impl Into<Box<[u8]>>) -> Result<Self, ElementTableError> {
        if !matches!(element_bytes, 1 | 2 | 4 | 8) {
            return Err(ElementTableError::Width(element_bytes));
        }
        let bytes = bytes.into();
        if bytes.len().checked_rem(usize::from(element_bytes)) != Some(0) {
            return Err(ElementTableError::Partial(bytes.len()));
        }
        Ok(Self {
            element_bytes,
            bytes,
        })
    }

    /// Returns the width of one element in bytes.
    #[must_use]
    pub const fn element_bytes(&self) -> u8 {
        self.element_bytes
    }

    /// Returns the number of elements.
    #[must_use]
    pub fn len(&self) -> usize {
        self.bytes
            .len()
            .checked_div(usize::from(self.element_bytes))
            .unwrap_or(0)
    }

    /// Returns `true` if the table holds no element.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    /// Returns the elements' bytes, little-endian, back to back.
    #[must_use]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    /// Iterates over the elements' bits, each zero-extended to 64 bits.
    pub fn elements(&self) -> impl Iterator<Item = u64> + '_ {
        self.bytes
            .chunks_exact(usize::from(self.element_bytes))
            .map(|element| {
                let mut word = [0u8; 8];
                word.get_mut(..element.len())
                    .unwrap_or_default()
                    .copy_from_slice(element);
                u64::from_le_bytes(word)
            })
    }
}

impl<T: Target> Emit<T> for ElementTable {
    /// Emits the width, then the bytes.
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        Emit::<T>::emit(&self.element_bytes, writer)?;
        Emit::<T>::emit(&*self.bytes, writer)
    }
}

impl From<ElementTable> for (u8, Vec<u8>) {
    fn from(table: ElementTable) -> Self {
        (table.element_bytes, table.bytes.into_vec())
    }
}

impl TryFrom<(u8, Vec<u8>)> for ElementTable {
    type Error = ElementTableError;

    fn try_from((element_bytes, bytes): (u8, Vec<u8>)) -> Result<Self, Self::Error> {
        Self::new(element_bytes, bytes)
    }
}

impl fmt::Display for ElementTable {
    /// Writes the elements as `{1, 2, 3}`, each in hexadecimal past 9.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("{")?;
        for (i, element) in self.elements().enumerate() {
            if i > 0 {
                f.write_str(", ")?;
            }
            if element > 9 {
                write!(f, "{element:#x}")?;
            } else {
                write!(f, "{element}")?;
            }
        }
        f.write_str("}")
    }
}

#[cfg(test)]
mod tests {
    use super::{ElementTable, ElementTableError};

    /// A table is whole elements of a machine width, read little-endian.
    #[test]
    fn a_table_is_whole_elements_of_a_machine_width() {
        let table = ElementTable::new(4, vec![1, 0, 0, 0, 0xff, 0xff, 0xff, 0x7f]).expect("valid");
        assert_eq!(table.len(), 2);
        assert_eq!(table.elements().collect::<Vec<_>>(), vec![1, 0x7fff_ffff]);
        assert_eq!(table.to_string(), "{1, 0x7fffffff}");
        let wide = ElementTable::new(8, u64::MAX.to_le_bytes().to_vec()).expect("valid");
        assert_eq!(wide.elements().collect::<Vec<_>>(), vec![u64::MAX]);
        assert_eq!(
            ElementTable::new(3, vec![0; 6]),
            Err(ElementTableError::Width(3))
        );
        assert_eq!(
            ElementTable::new(2, vec![0; 5]),
            Err(ElementTableError::Partial(5))
        );
        assert!(ElementTable::new(1, Vec::new()).is_ok_and(|empty| empty.is_empty()));
    }
}
