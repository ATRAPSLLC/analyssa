//! [`AnalysisCache`] - per-method [`FunctionAnalyses`], keyed by the host's
//! method identity.
//!
//! [`FunctionAnalyses`] memoizes the analyses of *one* function. A driver that
//! walks a whole program needs one per method and needs them to outlive the
//! visit that created them, which is what this holds.
//!
//! Together the two halves are the `(method, analysis)` key: the map selects
//! the function, [`AnalysisKind`](crate::analysis::cache::AnalysisKind) selects which of
//! its analyses is meant.
//!
//! # Invalidation
//!
//! [`AnalysisCache::invalidate`] drops a method's analyses. A host wires it to
//! [`SsaPassHost::invalidate_analyses`](crate::scheduling::SsaPassHost::invalidate_analyses),
//! which the scheduler calls after every pass run that changed a method, so the
//! next pass in the same iteration sees analyses of the current IR. Within a
//! single run over immutable IR nothing needs to call it - the borrow already
//! guarantees freshness - so it exists for the iterative case, where the program
//! changes underneath the analyses.
//!
//! [`FunctionAnalyses`]: crate::analysis::cache::FunctionAnalyses

use std::{
    collections::VecDeque,
    hash::Hash,
    num::NonZeroUsize,
    sync::{
        Arc, Mutex, OnceLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use rustc_hash::FxHashMap;

/// How many lookups a cache served and how many it had to compute.
///
/// The instrumented count: `misses` is the number of times an analysis set was
/// actually built, so a driver that visits a method repeatedly should show one
/// miss and many hits for it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct CacheStats {
    /// Lookups served from an existing entry.
    pub hits: usize,
    /// Lookups that had to build a new entry.
    pub misses: usize,
}

/// Per-method analysis sets, built on first use and reused thereafter.
///
/// Generic over the host's method identity `K` and over the entry type `V`, so
/// a host can cache its own richer per-function handle rather than
/// [`FunctionAnalyses`] directly - `analysir` pairs the analyses with its own
/// function wrapper, for instance.
///
/// # Concurrency
///
/// Entries are handed out as [`Arc`]s and the map lock is released before the
/// caller touches one, so an analysis runs with no lock held: two threads
/// asking for *different* methods never contend. Each key has one slot, and
/// the builder runs for it once: a second thread missing the same key waits
/// for the first's build and shares its entry, so a method's analyses are
/// built once however many threads ask for them at once. A builder must not
/// ask for its own key. One that panics leaves the key unbuilt, and the next
/// lookup builds it.
///
/// # Capacity
///
/// [`AnalysisCache::new`] keeps every entry for the life of the cache. A driver
/// that visits a large program holds the analyses of every method it has
/// touched, however long ago, and most of those are never asked for again:
/// [`AnalysisCache::bounded`] keeps at most a fixed number, and when a new entry
/// would exceed it the entry inserted earliest is dropped. A dropped method is
/// rebuilt on its next lookup, and an [`Arc`] already handed out stays valid
/// for as long as its holder keeps it.
///
/// [`FunctionAnalyses`]: crate::analysis::cache::FunctionAnalyses
#[derive(Debug)]
pub struct AnalysisCache<K, V> {
    /// The entries held.
    entries: Mutex<Entries<K, V>>,
    /// Lock-free hit counter.
    hits: AtomicUsize,
    /// Lock-free miss counter.
    misses: AtomicUsize,
}

/// The slot one key's entry is built into: shared by every thread asking for
/// the key while it is built, and the entry once it is.
type Slot<V> = Arc<OnceLock<Arc<V>>>;

/// The entries of an [`AnalysisCache`], and the order they were inserted in.
#[derive(Debug)]
struct Entries<K, V> {
    /// Method identity to `(generation, slot)`.
    map: FxHashMap<K, (u64, Slot<V>)>,
    /// `(key, generation)` in earliest-insertion order. Stale entries from
    /// O(1) removals are skipped lazily during eviction.
    order: VecDeque<(K, u64)>,
    /// Monotonic generation counter for distinguishing re-insertions.
    next_gen: u64,
    /// The most entries held at once, or `None` for no limit.
    capacity: Option<NonZeroUsize>,
}

impl<K, V> Default for AnalysisCache<K, V> {
    fn default() -> Self {
        Self {
            entries: Mutex::new(Entries {
                map: FxHashMap::default(),
                order: VecDeque::new(),
                next_gen: 0,
                capacity: None,
            }),
            hits: AtomicUsize::new(0),
            misses: AtomicUsize::new(0),
        }
    }
}

impl<K: Eq + Hash + Clone, V> AnalysisCache<K, V> {
    /// Builds an empty cache.
    ///
    /// Nothing is computed up front; entries are built lazily on first lookup
    /// through [`get_or_insert_with`](Self::get_or_insert_with), and the
    /// hit/miss counters start at zero.
    ///
    /// # Returns
    ///
    /// A cache holding no analysis sets.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds an empty cache that holds at most `capacity` entries.
    ///
    /// Inserting a new entry into a full cache drops the one inserted earliest;
    /// a hit does not renew an entry. See the type's *Capacity* section.
    ///
    /// # Arguments
    ///
    /// * `capacity` - The most entries held at once.
    ///
    /// # Returns
    ///
    /// A cache holding no analysis sets.
    #[must_use]
    pub fn bounded(capacity: NonZeroUsize) -> Self {
        let cache = Self::default();
        if let Ok(mut entries) = cache.entries.lock() {
            entries.capacity = Some(capacity);
        }
        cache
    }

    /// Returns `key`'s analysis set, building it with `make` on first use.
    ///
    /// A hit clones the stored [`Arc`] and returns immediately. On a miss
    /// `make` runs **without the map lock held** - analyses can be expensive
    /// and must not serialize unrelated methods - into the key's slot, and a
    /// thread missing the same key meanwhile waits for it rather than building
    /// again: the entry is built once, and every caller gets that one. A
    /// bounded cache that is full drops its earliest entry to make room. A
    /// poisoned lock (another thread panicked mid-update) falls back to
    /// returning the freshly built, uncached value rather than propagating the
    /// panic: the cache holds only derived facts, so a correct answer is still
    /// available.
    ///
    /// # Arguments
    ///
    /// * `key` - Method identity to look up or populate.
    /// * `make` - Builder invoked once on a miss to produce the analysis set;
    ///   it must not ask for `key` itself.
    ///
    /// # Returns
    ///
    /// A shared [`Arc`] to `key`'s analysis set.
    pub fn get_or_insert_with<F>(&self, key: &K, make: F) -> Arc<V>
    where
        F: FnOnce() -> V,
    {
        let Ok(slot) = self.entries.lock().map(|mut entries| entries.slot(key)) else {
            // A poisoned lock means another thread panicked mid-update. The
            // cache holds only derived facts, so the caller still gets a
            // correct - merely uncached - answer.
            self.record(false);
            return Arc::new(make());
        };
        let mut built = false;
        let entry = Arc::clone(slot.get_or_init(|| {
            built = true;
            Arc::new(make())
        }));
        self.record(!built);
        entry
    }

    /// Drops `key`'s analyses, so the next lookup rebuilds them.
    ///
    /// A host calls this from
    /// [`SsaPassHost::invalidate_analyses`](crate::scheduling::SsaPassHost::invalidate_analyses):
    /// when a pass rewrites a method's SSA the cached facts no longer describe
    /// it, and removing the entry forces the next [`get_or_insert_with`](Self::get_or_insert_with)
    /// to recompute from the current IR. A missing key is a no-op, and a
    /// poisoned lock is swallowed - a failed invalidation only risks a stale
    /// entry, never a crash.
    ///
    /// # Arguments
    ///
    /// * `key` - Method identity whose analyses should be discarded.
    pub fn invalidate(&self, key: &K) {
        if let Ok(mut entries) = self.entries.lock() {
            entries.remove(key);
        }
    }

    /// Returns the hit/miss counts accumulated so far.
    ///
    /// A snapshot copy of the counters, not a live handle. A poisoned lock
    /// yields the default (all-zero) [`CacheStats`] rather than panicking, so
    /// instrumentation can never take down a caller.
    ///
    /// # Returns
    ///
    /// The [`CacheStats`] recorded up to this call.
    #[must_use]
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
        }
    }

    /// Records one lookup outcome using lock-free atomic counters.
    fn record(&self, hit: bool) {
        if hit {
            self.hits.fetch_add(1, Ordering::Relaxed);
        } else {
            self.misses.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl<K: Eq + Hash + Clone, V> Entries<K, V> {
    /// The slot of `key`'s entry, made where it has none.
    ///
    /// A bounded cache drops its earliest entries until a new one fits; a
    /// dropped slot whose entry is still being built is built all the same,
    /// for the threads that hold it.
    fn slot(&mut self, key: &K) -> Slot<V> {
        if let Some((_, existing)) = self.map.get(key) {
            return Arc::clone(existing);
        }
        let slot = Slot::default();
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1);
        self.map
            .insert(key.clone(), (generation, Arc::clone(&slot)));
        if let Some(capacity) = self.capacity {
            self.order.push_back((key.clone(), generation));
            while self.map.len() > capacity.get() {
                let Some((oldest, oldest_gen)) = self.order.pop_front() else {
                    break;
                };
                if self
                    .map
                    .get(&oldest)
                    .is_some_and(|(cur_gen, _)| *cur_gen == oldest_gen)
                {
                    self.map.remove(&oldest);
                }
            }
            // Periodically compact dead queue entries when invalidate churn
            // leaves many stale tombstones.
            if self.order.len() > capacity.get().saturating_mul(4) {
                self.order
                    .retain(|(k, g)| self.map.get(k).is_some_and(|(cur_gen, _)| *cur_gen == *g));
            }
        }
        slot
    }

    /// Drops `key`'s entry in O(1); stale queue records are skipped on eviction.
    fn remove(&mut self, key: &K) {
        self.map.remove(key);
    }
}

#[cfg(test)]
mod tests {
    use std::{
        cell::Cell,
        panic::{AssertUnwindSafe, catch_unwind},
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        thread,
        time::Duration,
    };

    use super::*;

    /// A repeated lookup of the same key builds the entry exactly once and
    /// serves the cached [`Arc`] thereafter, leaving one miss and the rest hits.
    #[test]
    fn an_entry_is_built_once_and_then_served() {
        let cache: AnalysisCache<u32, u32> = AnalysisCache::new();
        let builds = Cell::new(0);
        let mut build = || {
            builds.set(builds.get() + 1);
            builds.get()
        };

        assert_eq!(*cache.get_or_insert_with(&7, &mut build), 1);
        assert_eq!(*cache.get_or_insert_with(&7, &mut build), 1);
        assert_eq!(*cache.get_or_insert_with(&7, &mut build), 1);

        assert_eq!(builds.get(), 1);
        assert_eq!(cache.stats(), CacheStats { hits: 2, misses: 1 });
    }

    /// **Two threads missing one method build it once.** The first thread's
    /// build waits until the second has asked for the same key; the second
    /// waits for that build rather than running its own, and both get the one
    /// entry, counted as one miss and one hit.
    #[test]
    fn two_threads_missing_one_method_build_it_once() {
        let cache: Arc<AnalysisCache<u32, u32>> = Arc::new(AnalysisCache::new());
        let builds = Arc::new(AtomicUsize::new(0));
        let (asked, waiting) = mpsc::channel::<()>();
        let first = {
            let (cache, builds) = (Arc::clone(&cache), Arc::clone(&builds));
            thread::spawn(move || {
                *cache.get_or_insert_with(&7, || {
                    builds.fetch_add(1, Ordering::SeqCst);
                    // The second thread has asked by the time this build
                    // ends, and is waiting for it.
                    let _ = waiting.recv();
                    thread::sleep(Duration::from_millis(50));
                    11
                })
            })
        };
        while builds.load(Ordering::SeqCst) == 0 {
            thread::yield_now();
        }
        let second = {
            let (cache, builds) = (Arc::clone(&cache), Arc::clone(&builds));
            thread::spawn(move || {
                let _ = asked.send(());
                *cache.get_or_insert_with(&7, || {
                    builds.fetch_add(1, Ordering::SeqCst);
                    22
                })
            })
        };
        let answers = (first.join().ok(), second.join().ok());
        assert_eq!(answers, (Some(11), Some(11)));
        assert_eq!(builds.load(Ordering::SeqCst), 1, "built once");
        assert_eq!(cache.stats(), CacheStats { hits: 1, misses: 1 });
    }

    /// **A build that panics leaves its method unbuilt.** The next lookup
    /// builds it.
    #[test]
    fn a_build_that_panics_leaves_its_method_to_build_again() {
        let cache: AnalysisCache<u32, u32> = AnalysisCache::new();
        let panicked = catch_unwind(AssertUnwindSafe(|| {
            cache.get_or_insert_with(&3, || panic!("the build fails"))
        }));
        assert!(panicked.is_err());
        assert_eq!(*cache.get_or_insert_with(&3, || 4), 4);
    }

    /// Distinct keys are cached independently: a second key gets its own entry,
    /// and re-requesting the first returns its original value, not the new
    /// builder's output.
    #[test]
    fn distinct_keys_get_distinct_entries() {
        let cache: AnalysisCache<u32, u32> = AnalysisCache::new();

        assert_eq!(*cache.get_or_insert_with(&1, || 10), 10);
        assert_eq!(*cache.get_or_insert_with(&2, || 20), 20);
        assert_eq!(*cache.get_or_insert_with(&1, || 99), 10);

        assert_eq!(cache.stats().misses, 2);
    }

    /// Invalidating a key drops its entry so the next lookup rebuilds from the
    /// current builder, and the rebuild is counted as a fresh miss.
    #[test]
    fn invalidating_forces_a_rebuild() {
        let cache: AnalysisCache<u32, u32> = AnalysisCache::new();

        assert_eq!(*cache.get_or_insert_with(&1, || 10), 10);
        cache.invalidate(&1);
        assert_eq!(*cache.get_or_insert_with(&1, || 20), 20);

        assert_eq!(cache.stats().misses, 2, "the rebuild is a miss");
    }

    /// Invalidation is scoped to its key: dropping one method's analyses leaves
    /// every other method's cached entry intact.
    #[test]
    fn invalidating_leaves_other_methods_alone() {
        let cache: AnalysisCache<u32, u32> = AnalysisCache::new();

        let _ = cache.get_or_insert_with(&1, || 10);
        let _ = cache.get_or_insert_with(&2, || 20);
        cache.invalidate(&1);

        assert_eq!(*cache.get_or_insert_with(&2, || 99), 20);
    }

    /// A bounded cache of two.
    fn two() -> AnalysisCache<u32, u32> {
        AnalysisCache::bounded(NonZeroUsize::MIN.saturating_add(1))
    }

    /// A bounded cache drops the entry inserted earliest when a new one would
    /// exceed its capacity, rebuilds the dropped method on its next lookup, and
    /// leaves the entries that stayed alone.
    #[test]
    fn a_full_cache_drops_the_earliest_entry() {
        let cache = two();

        let _ = cache.get_or_insert_with(&1, || 10);
        let _ = cache.get_or_insert_with(&2, || 20);
        let _ = cache.get_or_insert_with(&3, || 30);

        assert_eq!(*cache.get_or_insert_with(&2, || 99), 20, "2 stayed");
        assert_eq!(*cache.get_or_insert_with(&3, || 99), 30, "3 stayed");
        assert_eq!(*cache.get_or_insert_with(&1, || 11), 11, "1 was rebuilt");
        assert_eq!(cache.stats(), CacheStats { hits: 2, misses: 4 });
    }

    /// A hit does not renew an entry: the one inserted earliest goes first even
    /// when it was the last one asked for.
    #[test]
    fn a_hit_does_not_renew_an_entry() {
        let cache = two();

        let _ = cache.get_or_insert_with(&1, || 10);
        let _ = cache.get_or_insert_with(&2, || 20);
        let _ = cache.get_or_insert_with(&1, || 99);
        let _ = cache.get_or_insert_with(&3, || 30);

        assert_eq!(*cache.get_or_insert_with(&1, || 11), 11, "1 went first");
    }

    /// An [`Arc`] handed out before its entry was dropped stays usable, and an
    /// invalidated key frees its slot so a later insert drops nothing.
    #[test]
    fn a_dropped_entry_stays_valid_for_its_holder() {
        let cache = two();

        let held = cache.get_or_insert_with(&1, || 10);
        let _ = cache.get_or_insert_with(&2, || 20);
        let _ = cache.get_or_insert_with(&3, || 30);
        assert_eq!(*held, 10);
        assert_eq!(*cache.get_or_insert_with(&1, || 11), 11, "1 was dropped");

        cache.invalidate(&3);
        let _ = cache.get_or_insert_with(&4, || 40);
        assert_eq!(*cache.get_or_insert_with(&1, || 99), 11, "1 stayed");
    }

    /// An unbounded cache never drops an entry.
    #[test]
    fn an_unbounded_cache_keeps_everything() {
        let cache: AnalysisCache<u32, u32> = AnalysisCache::new();

        for key in 0..64 {
            let _ = cache.get_or_insert_with(&key, || key);
        }

        for key in 0..64 {
            assert_eq!(*cache.get_or_insert_with(&key, || 999), key);
        }
        assert_eq!(
            cache.stats(),
            CacheStats {
                hits: 64,
                misses: 64
            }
        );
    }
}
