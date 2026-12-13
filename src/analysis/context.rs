//! The facts about one host's target an analysis needs and cannot derive.
//!
//! [`SsaFunction`] is generic over its [`Target`] but
//! carries no *instance* of it: `T` is how the crate names a host's types, not
//! a value holding the host's facts. So a fact that belongs to the running
//! host - the machine its code runs on ([`Machine`]), what its image holds,
//! how much work an analysis may do - cannot be asked of the function. It has
//! to be handed in.
//!
//! [`AnalysisContext`] is those facts in one value, borrowed for the length of
//! an analysis. A pass receives one through its
//! [`PassEnv`](crate::scheduling::PassEnv); a caller running an analysis
//! directly builds one with [`AnalysisContext::new`] and adds what it has.
//!
//! [`Target`]: crate::target::Target
//! [`Machine`]: crate::analysis::Machine

use std::{
    fmt,
    ops::{Range, RangeInclusive},
    sync::{Arc, Mutex, PoisonError, Weak},
};

use crate::{
    analysis::{
        budget::{Budget, Rounds, WorkBudget},
        consts::Machine,
        execution::LibraryModel,
        image::{ImageData, ImageSnapshotId},
    },
    interrupt::{Interrupt, Probe},
    ir::function::{SsaFunction, Stamp},
    target::Target,
};

/// What a host knows the functions its code calls do ([`LibraryModel`]), by
/// the call.
///
/// The host names the function a call reaches and holds what its catalog
/// states of it; an analysis of one function knows neither. A call this
/// answers `None` for does what nothing states.
pub trait CallModels: fmt::Debug + Send + Sync {
    /// The model of the function the call at `instruction` of `block` calls,
    /// where the host states one.
    fn model(&self, block: usize, instruction: usize) -> Option<LibraryModel>;
}

/// Where an analysis reads what the called functions do
/// ([`AnalysisContext::call_model`]).
#[derive(Clone, Copy)]
enum Models<'a> {
    /// Nothing states it.
    Unstated,
    /// The analysed function's own facts state it, as its target reads them
    /// ([`Target::call_model`]): a change of them renews the function's
    /// state, so an answer kept of that state holds under them as well.
    Own,
    /// A host's catalog states it, apart from the function: an analysis
    /// under it keeps nothing ([`AnalysisContext::key`]).
    Catalog(&'a dyn CallModels),
}

/// What an analysis's answer can depend on of an [`AnalysisContext`], in a
/// form two contexts compare by ([`AnalysisContext::key`]): an answer found
/// for a function in one state under one key is its answer under every
/// context of that key, for the function in that state.
///
/// The interrupt is no part of it: an answer it stopped is no answer, and
/// is kept by nothing.
///
/// A context that cannot be compared has no key; its holder may still keep
/// its answers for itself under a key no other context has
/// ([`Self::unique`]).
///
/// Every key of the same inputs holds one value of them, however many
/// contexts and functions ask, so a key costs a reference and two keys
/// compare by which value they hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ContextKey(Identity);

impl ContextKey {
    /// A key no other context has: its holder keeps the answers of a
    /// context with no key of its own ([`AnalysisContext::key`]) for itself,
    /// and no other context reads them.
    #[must_use]
    pub fn unique() -> Self {
        Self(Identity::Unique(Stamp::fresh()))
    }
}

/// What a [`ContextKey`] stands for.
#[derive(Debug, Clone)]
enum Identity {
    /// Every input an analysis reads of the context, one value for every
    /// context of the same inputs ([`Compared::of`]).
    Compared(Arc<Compared>),
    /// A key no other context has.
    Unique(Stamp),
}

impl PartialEq for Identity {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            // The same inputs are one value while a key holds it.
            (Self::Compared(one), Self::Compared(other)) => Arc::ptr_eq(one, other),
            (Self::Unique(one), Self::Unique(other)) => one == other,
            (Self::Compared(_), Self::Unique(_)) | (Self::Unique(_), Self::Compared(_)) => false,
        }
    }
}

impl Eq for Identity {}

/// The inputs keys stand for, one value of each set of inputs while some
/// key holds it ([`Compared::of`]).
static COMPARED: Mutex<Vec<Weak<Compared>>> = Mutex::new(Vec::new());

/// The inputs an analysis reads of a context, compared ([`ContextKey`]).
#[derive(Debug)]
struct Compared {
    /// The machine as the host states it.
    machine: Machine,
    /// The image's certified identity ([`ImageData::snapshot_identity`]),
    /// `None` where the context holds no image.
    image: Option<ImageSnapshotId>,
    /// The limits of the work budget an analysis's answer can read
    /// ([`WorkBudget::read_by_analyses`]).
    budget: WorkBudget,
    /// The attested disjoint numeric ranges.
    disjoint_numeric: Box<[Range<u64>]>,
    /// The addresses no mapping holds.
    reserved: Box<[RangeInclusive<u64>]>,
    /// Whether the analysed function's own facts state what its calls do
    /// ([`AnalysisContext::with_own_models`]).
    own_models: bool,
}

impl Compared {
    /// The one value of the inputs `context` gives, `image` its image's
    /// certified identity: the one some key holds already, else made and
    /// shared from here on.
    fn of(context: &AnalysisContext<'_>, image: Option<ImageSnapshotId>) -> Arc<Self> {
        let own_models = matches!(context.models, Models::Own);
        let budget = context.budget.read_by_analyses();
        let mut held = COMPARED.lock().unwrap_or_else(PoisonError::into_inner);
        held.retain(|compared| compared.strong_count() > 0);
        let found = held.iter().filter_map(Weak::upgrade).find(|compared| {
            compared.machine == context.machine
                && compared.image == image
                && compared.budget == budget
                && *compared.disjoint_numeric == *context.disjoint_numeric
                && *compared.reserved == *context.reserved
                && compared.own_models == own_models
        });
        found.unwrap_or_else(|| {
            let made = Arc::new(Self {
                machine: context.machine,
                image,
                budget,
                disjoint_numeric: context.disjoint_numeric.into(),
                reserved: context.reserved.into(),
                own_models,
            });
            held.push(Arc::downgrade(&made));
            made
        })
    }
}

/// Target-instance facts, the image oracle, and the work budget.
#[derive(Clone, Copy)]
pub struct AnalysisContext<'a> {
    /// The machine the analysed code runs on, as the host states it.
    machine: Machine,
    /// What the image holds, when the host can say.
    image: Option<&'a dyn ImageData>,
    /// How much work an analysis may do.
    budget: WorkBudget,
    /// Attested disjoint numeric ranges of the current execution root.
    disjoint_numeric: &'a [Range<u64>],
    /// Numeric addresses no mapping of the program ever holds, as the host
    /// states them ([`Self::with_reserved`]).
    reserved: &'a [RangeInclusive<u64>],
    /// What the functions the analysed code calls do, and where it is read.
    models: Models<'a>,
    /// What the analysis asks whether it must stop, when the host can be
    /// stopped ([`Self::with_interrupt`]).
    interrupt: Probe<'a>,
}

impl<'a> AnalysisContext<'a> {
    /// A context of `machine`, with no image and the default budgets.
    #[must_use]
    pub const fn new(machine: Machine) -> Self {
        Self {
            machine,
            image: None,
            budget: WorkBudget::DEFAULT,
            disjoint_numeric: &[],
            reserved: &[],
            models: Models::Unstated,
            interrupt: Probe::none(),
        }
    }

    /// Returns this context with `models`, a host's catalog read apart from
    /// the function, as what the called functions do: an analysis under it
    /// keeps nothing ([`Self::key`]).
    #[must_use]
    pub const fn with_models(mut self, models: &'a dyn CallModels) -> Self {
        self.models = Models::Catalog(models);
        self
    }

    /// Returns this context with what the analysed function's own facts
    /// state of its calls as what the called functions do, read through its
    /// target ([`Target::call_model`]): every pass over the function, and
    /// every reader of it after, reads the same models of the same state.
    #[must_use]
    pub const fn with_own_models(mut self) -> Self {
        self.models = Models::Own;
        self
    }

    /// What the function the call at `instruction` of `block` of `ir` calls
    /// does, where this context's models state it.
    #[must_use]
    pub fn call_model<T: Target>(
        &self,
        ir: &SsaFunction<T>,
        block: usize,
        instruction: usize,
    ) -> Option<LibraryModel> {
        match self.models {
            Models::Unstated => None,
            Models::Own => T::call_model(ir, block, instruction),
            Models::Catalog(models) => models.model(block, instruction),
        }
    }

    /// Returns this context with `interrupt` as what its analyses ask whether
    /// they must stop: a pipeline asks before each pass, and one stopped
    /// reports it rather than a result
    /// ([`PipelineReport::interrupted`](crate::scheduling::PipelineReport::interrupted)).
    #[must_use]
    pub const fn with_interrupt(mut self, interrupt: &'a dyn Interrupt) -> Self {
        self.interrupt = Probe::of(interrupt);
        self
    }

    /// What the analysis asks whether it must stop:
    /// [`NeverInterrupted`](crate::interrupt::NeverInterrupted) where the host gave no interrupt.
    #[must_use]
    pub fn interrupt(&self) -> &'a dyn Interrupt {
        self.interrupt.interrupt()
    }

    /// What the analysis asks whether it must stop, as an analysis holds it:
    /// what a recovery's options and a fixpoint's rounds ask
    /// ([`Self::rounds`]).
    #[must_use]
    pub const fn probe(&self) -> Probe<'a> {
        self.interrupt
    }

    /// Whether the host wants the analysis to stop now; never where it gave
    /// no interrupt.
    #[must_use]
    pub fn interrupted(&self) -> bool {
        self.interrupt.interrupted()
    }

    /// Returns this context with `image` as its image oracle.
    #[must_use]
    pub const fn with_image(mut self, image: &'a dyn ImageData) -> Self {
        self.image = Some(image);
        self
    }

    /// Borrows the attested numeric ranges for one execution.
    pub fn with_disjoint_numeric<'range>(
        self,
        ranges: &'range [Range<u64>],
    ) -> AnalysisContext<'range>
    where
        'a: 'range,
    {
        AnalysisContext {
            machine: self.machine,
            image: self.image,
            budget: self.budget,
            disjoint_numeric: ranges,
            reserved: self.reserved,
            models: self.models,
            interrupt: self.interrupt,
        }
    }

    /// Borrows this execution's disjoint numeric ranges.
    pub const fn disjoint_numeric(&self) -> &[Range<u64>] {
        self.disjoint_numeric
    }

    /// Returns this context with `reserved` as the numeric addresses no
    /// mapping of the program ever holds: what its kernel keeps for itself
    /// (Linux keeps the last page of the address space for the error values
    /// its calls return). A store the program makes that can land only there
    /// faults its path, found as
    /// [`FindingKind::UnmappedWrite`](crate::analysis::execution::FindingKind::UnmappedWrite).
    #[must_use]
    pub const fn with_reserved(mut self, reserved: &'a [RangeInclusive<u64>]) -> Self {
        self.reserved = reserved;
        self
    }

    /// The numeric addresses no mapping of the program ever holds
    /// ([`Self::with_reserved`]).
    #[must_use]
    pub const fn reserved(&self) -> &'a [RangeInclusive<u64>] {
        self.reserved
    }

    /// Returns this context with `budget` as its work budget.
    #[must_use]
    pub const fn with_budget(mut self, budget: WorkBudget) -> Self {
        self.budget = budget;
        self
    }

    /// Returns the machine the analysed code runs on: as the host states it,
    /// its byte order where it states none the order the image stores its
    /// values in.
    ///
    /// An analysis that reads memory a byte at a time needs the byte order to
    /// take a byte of a wider value, and answers nothing where neither the
    /// host nor an image says rather than guess.
    #[must_use]
    pub fn machine(&self) -> Machine {
        Machine {
            byte_order: self
                .machine
                .byte_order
                .or_else(|| self.image.map(|image| image.endianness())),
            ..self.machine
        }
    }

    /// Returns the image oracle, when the host supplied one.
    #[must_use]
    pub const fn image(&self) -> Option<&'a dyn ImageData> {
        self.image
    }

    /// Returns the work budget.
    #[must_use]
    pub const fn budget(&self) -> &WorkBudget {
        &self.budget
    }

    /// Returns what of this context an analysis's answer can depend on
    /// ([`ContextKey`]), or `None` where a part of it cannot be compared: an
    /// image that certifies no identity ([`ImageData::snapshot_identity`]),
    /// or models of the calls a catalog states apart from the function
    /// ([`Self::with_models`]).
    ///
    /// An image's identity alone authorizes no reuse; the key is that
    /// identity together with every other input an analysis reads of the
    /// context, and the function's state is the rest of what it reads.
    #[must_use]
    pub fn key(&self) -> Option<ContextKey> {
        let image = match self.image {
            Some(image) => Some(image.snapshot_identity()?),
            None => None,
        };
        if matches!(self.models, Models::Catalog(_)) {
            return None;
        }
        Some(ContextKey(Identity::Compared(Compared::of(self, image))))
    }

    /// The rounds a fixpoint loop may take under `budget`'s limit, each
    /// asking first whether the host wants the analysis to stop
    /// ([`Rounds::next_round`]).
    #[must_use]
    pub fn rounds(&self, budget: Budget) -> Rounds<'a> {
        self.budget.rounds(budget).asking(self.interrupt)
    }
}

impl fmt::Debug for AnalysisContext<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnalysisContext")
            .field("machine", &self.machine)
            .field("has_image", &self.image.is_some())
            .field("own_models", &matches!(self.models, Models::Own))
            .field("catalog_models", &matches!(self.models, Models::Catalog(_)))
            .field("reserved", &self.reserved)
            .field("budget", &self.budget)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{Arc, Weak};

    use super::{AnalysisContext, ContextKey, Identity};
    use crate::{
        analysis::budget::{Budget, WorkBudget},
        testing::MACHINE,
    };

    /// The value of the inputs `key` holds.
    fn compared(key: &ContextKey) -> Weak<super::Compared> {
        match &key.0 {
            Identity::Compared(compared) => Arc::downgrade(compared),
            Identity::Unique(_) => panic!("a context of inputs has a compared key"),
        }
    }

    /// **Every key of the same inputs holds one value of them, let go with
    /// the last key.** Two contexts of the same inputs give equal keys over
    /// one value; other inputs give another key; once no key holds a value,
    /// it is gone, and a key asked again makes it anew.
    #[test]
    fn keys_of_the_same_inputs_hold_one_value() {
        let budget = WorkBudget::DEFAULT.with_limit(Budget::RangeRounds, 7_331);
        let context = AnalysisContext::new(MACHINE).with_budget(budget);
        let (one, two) = (
            context.key(),
            AnalysisContext::new(MACHINE).with_budget(budget).key(),
        );
        let (Some(one), Some(two)) = (one, two) else {
            panic!("contexts of inputs that compare have keys");
        };
        assert_eq!(one, two);
        let value = compared(&one);
        assert!(Weak::ptr_eq(&value, &compared(&two)), "one value");
        let other = AnalysisContext::new(MACHINE).key();
        assert_ne!(Some(&one), other.as_ref(), "other inputs, another key");
        assert_ne!(one, ContextKey::unique());
        drop((one, two));
        assert!(value.upgrade().is_none(), "let go with the last key");
        assert!(
            context
                .key()
                .is_some_and(|again| compared(&again).upgrade().is_some())
        );
    }

    /// **Keys compare the budgets an analysis reads.** Two contexts whose
    /// budgets differ only in how often passes run (dead-code and pipeline
    /// rounds) key alike; one whose range fixpoint may take another number
    /// of rounds keys apart.
    #[test]
    fn keys_compare_the_budgets_analyses_read() {
        let base = WorkBudget::DEFAULT;
        let scheduled = base
            .with_limit(Budget::DeadCodeRounds, 8)
            .with_limit(Budget::PipelineRounds, 3);
        let ranged = base.with_limit(Budget::RangeRounds, 5);
        let key = |budget| AnalysisContext::new(MACHINE).with_budget(budget).key();
        assert_eq!(key(base), key(scheduled), "passes' rounds are no answer's");
        assert_ne!(key(base), key(ranged), "a range fixpoint's rounds are");
        assert!(Budget::DeadCodeRounds.schedules_passes());
        assert!(!Budget::MemorySsaCells.schedules_passes());
    }
}
