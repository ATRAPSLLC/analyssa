//! The heap a value keeps alive beyond its own size.
//!
//! [`HeapBytes`] answers what dropping a value would free beyond the bytes it
//! occupies where it sits: every buffer it owns, counted at its capacity (the
//! room allocated, not the part in use), and what that buffer's elements own
//! in turn. A host weighs what it keeps against a memory budget with it.
//!
//! A payload an [`Arc`] holds is counted by none of its holders. It is shared
//! with every other holder, often with an interner that made it, and dropping
//! one holder frees none of it.
//!
//! Plain data owns no heap: [`heap_free!`](crate::heap_free) states so for a
//! type, and refuses one that is not `Copy`, which could own a buffer.

use std::sync::Arc;

use smallvec::{Array, SmallVec};

/// The heap a value keeps alive beyond its own size.
pub trait HeapBytes {
    /// The bytes on the heap this value keeps alive beyond its own size: each
    /// buffer it owns at its capacity, with what the buffer's elements own,
    /// and nothing of an [`Arc`]'s shared payload.
    fn heap_bytes(&self) -> usize;
}

/// Implements [`HeapBytes`] as zero for types of plain data, each bounded
/// `Copy`: a type that stops being `Copy`, and so may own a buffer, no longer
/// compiles here and needs an implementation that counts it.
///
/// # Examples
///
/// ```
/// use analyssa::heap::HeapBytes;
///
/// #[derive(Clone, Copy)]
/// struct Point {
///     x: i32,
///     y: i32,
/// }
/// analyssa::heap_free!(Point);
/// assert_eq!(Point { x: 1, y: 2 }.heap_bytes(), 0);
/// ```
#[macro_export]
macro_rules! heap_free {
    ($($ty:ty),+ $(,)?) => {
        $(
            impl $crate::heap::HeapBytes for $ty
            where
                $ty: Copy,
            {
                fn heap_bytes(&self) -> usize {
                    0
                }
            }
        )+
    };
}

heap_free!(
    bool, char, u8, u16, u32, u64, u128, usize, i8, i16, i32, i64, i128, isize, f32, f64
);

impl HeapBytes for str {
    fn heap_bytes(&self) -> usize {
        0
    }
}

impl HeapBytes for String {
    fn heap_bytes(&self) -> usize {
        self.capacity()
    }
}

impl<T: HeapBytes> HeapBytes for [T] {
    fn heap_bytes(&self) -> usize {
        self.iter().fold(0usize, |total, element| {
            total.saturating_add(element.heap_bytes())
        })
    }
}

impl<T: HeapBytes> HeapBytes for Vec<T> {
    fn heap_bytes(&self) -> usize {
        self.capacity()
            .saturating_mul(size_of::<T>())
            .saturating_add(self.as_slice().heap_bytes())
    }
}

impl<T: HeapBytes + ?Sized> HeapBytes for Box<T> {
    fn heap_bytes(&self) -> usize {
        size_of_val::<T>(self).saturating_add((**self).heap_bytes())
    }
}

impl<T: ?Sized> HeapBytes for Arc<T> {
    fn heap_bytes(&self) -> usize {
        0
    }
}

impl<T: HeapBytes> HeapBytes for Option<T> {
    fn heap_bytes(&self) -> usize {
        self.as_ref().map_or(0, HeapBytes::heap_bytes)
    }
}

impl<A: HeapBytes, B: HeapBytes> HeapBytes for (A, B) {
    fn heap_bytes(&self) -> usize {
        self.0.heap_bytes().saturating_add(self.1.heap_bytes())
    }
}

impl<A> HeapBytes for SmallVec<A>
where
    A: Array,
    A::Item: HeapBytes,
{
    fn heap_bytes(&self) -> usize {
        // Inline elements sit in the value itself; a spilled buffer is heap.
        let buffer = if self.spilled() {
            self.capacity().saturating_mul(size_of::<A::Item>())
        } else {
            0
        };
        buffer.saturating_add(self.as_slice().heap_bytes())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use smallvec::SmallVec;

    use super::HeapBytes;

    /// **A buffer counts at its capacity, an `Arc`'s payload not at all.** A
    /// `Vec` with spare room counts the room; its strings count their own
    /// capacity on top; a box counts what it points at; a shared `Arc` counts
    /// nothing however large its payload; a `SmallVec` counts only once it
    /// spills.
    #[test]
    fn a_buffer_counts_at_its_capacity_an_arcs_payload_not_at_all() {
        let mut words: Vec<u64> = Vec::with_capacity(10);
        words.push(7);
        assert_eq!(words.heap_bytes(), 10 * 8, "the room, not the one in use");
        let strings = vec![String::with_capacity(5), String::with_capacity(3)];
        assert_eq!(
            strings.heap_bytes(),
            strings.capacity() * size_of::<String>() + 5 + 3
        );
        let boxed: Box<[u32]> = vec![1, 2, 3].into_boxed_slice();
        assert_eq!(boxed.heap_bytes(), 12);
        let shared: Arc<Vec<u8>> = Arc::new(vec![0; 4096]);
        let holder = Arc::clone(&shared);
        assert_eq!(
            holder.heap_bytes(),
            0,
            "a shared payload belongs to no holder"
        );
        let mut inline: SmallVec<[u32; 2]> = SmallVec::new();
        inline.push(1);
        assert_eq!(inline.heap_bytes(), 0, "inline elements sit in the value");
        inline.extend([2, 3]);
        assert_eq!(
            inline.heap_bytes(),
            inline.capacity() * 4,
            "a spilled buffer"
        );
        assert_eq!(Some(String::with_capacity(9)).heap_bytes(), 9);
        assert_eq!(None::<String>.heap_bytes(), 0);
    }
}
