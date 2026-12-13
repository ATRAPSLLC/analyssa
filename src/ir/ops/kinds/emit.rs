//! The content encoding of each kinds type ([`Emit`]): a tag for its
//! variant, then its fields in declaration order.

use std::num::NonZeroU16;

use crate::{
    encoder::{ContentWriter, Emit},
    ir::{
        content::ContentSink,
        ops::kinds::{
            AccessPermission, AccessQualifiers, AtomicAccessWidth, AtomicOrdering, AtomicRmwOp,
            AtomicStatus, BarrierOp, BcdAdjustKind, BreakpointOp, CacheMaintenanceOp,
            CarrylessPart, CmpKind, CompareBlkData, CrcPolynomial, FenceKind, FloatFunctionKind,
            FpuControlKind, HardwareEngineOp, HintOp, HypervisorOp, InterruptReturnOp,
            KindedVecData, Locality, MachineStateOp, MemoryTagKind, NativeInstructionMetadata,
            NativeKindedData, PacKind, RcwProtection, RuntimeValueKind, ScalarCipherKind, SysRegOp,
            SystemOpKind, SystemTransactionKind, ThreadContextOp, TlbMaintenanceOp, TrapOp,
        },
    },
    target::Target,
};

/// Implements [`Emit`] for a unit enum whose variants encode as explicit `u16`
/// content tags.
macro_rules! emit_unit_enum {
    ($ty:ty { $($variant:ident => $tag:literal),+ $(,)? }) => {
        impl<T: Target> Emit<T> for $ty {
            fn emit<S: ContentSink<T> + ?Sized>(
                &self,
                writer: &mut ContentWriter<'_, T, S>,
            ) -> Result<(), S::Error> {
                let tag: u16 = match self {
                    $(Self::$variant => $tag,)+
                };
                Emit::emit(&tag, writer)
            }
        }
    };
}

impl<T: Target> Emit<T> for CompareBlkData {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            remaining,
            left_next,
            right_next,
            flags,
            left,
            right,
            count,
            flags_in,
            backward,
            element_bytes,
            while_equal,
            left_access,
            right_access,
        } = self;
        Emit::emit(remaining, writer)?;
        Emit::emit(left_next, writer)?;
        Emit::emit(right_next, writer)?;
        Emit::emit(flags, writer)?;
        Emit::emit(left, writer)?;
        Emit::emit(right, writer)?;
        Emit::emit(count, writer)?;
        Emit::emit(flags_in, writer)?;
        Emit::emit(backward, writer)?;
        Emit::emit(element_bytes, writer)?;
        Emit::emit(while_equal, writer)?;
        Emit::emit(left_access, writer)?;
        Emit::emit(right_access, writer)?;
        Ok(())
    }
}

emit_unit_enum!(AtomicStatus { Unspecified => 0, ZeroNonzero => 1, ZeroOne => 2, OneZero => 3 });

emit_unit_enum!(AccessPermission {
    Current => 0, Unprivileged => 1, Execute => 2, ShadowStack => 3,
    UnprivilegedShadowStack => 4,
});

emit_unit_enum!(AtomicAccessWidth {
    Bits8 => 0, Bits16 => 1, Bits32 => 2, Bits64 => 3,
    Bits128 => 4, Pointer => 5, Bits512 => 6,
});

emit_unit_enum!(RcwProtection { Enabled => 0, Regime => 1 });

emit_unit_enum!(AtomicOrdering {
    Relaxed => 0, Acquire => 1, Release => 2, AcqRel => 3,
    SeqCst => 4,
});

emit_unit_enum!(AtomicRmwOp {
    Xchg => 0, Add => 1, Sub => 2, And => 3,
    Or => 4, Xor => 5, Min => 6, Max => 7,
    AndNot => 8, MinU => 9, MaxU => 10, Neg => 11,
    FAdd => 12, FMax => 13, FMin => 14, FMaxNum => 15,
    FMinNum => 16,
});

emit_unit_enum!(BarrierOp {
    Serialize => 0, CommitStores => 1, CommitPersistent => 2, InstructionSync => 3,
    SpeculationBarrier => 4, ClearExclusive => 5, ErrorSync => 6, ClearBranchHistory => 7,
});

emit_unit_enum!(BcdAdjustKind {
    DecimalAddAdjust => 0, DecimalSubAdjust => 1, AsciiAddAdjust => 2, AsciiSubAdjust => 3,
    AsciiMulAdjust => 4, AsciiDivAdjust => 5,
});

emit_unit_enum!(BreakpointOp { Breakpoint => 0, UndefinedInstruction => 1, DebugHalt => 2, BreakpointInPlace => 3 });

emit_unit_enum!(CacheMaintenanceOp {
    InvalidateAll => 0, WriteBackInvalidateAll => 1, WriteBackAll => 2, FlushLine => 3,
    WriteBackLine => 4, DemoteLine => 5, ZeroLine => 6, EvictLine => 7,
    InvalidateBlock => 8, DataCacheOperation => 9, InstructionCacheOperation => 10,
});

emit_unit_enum!(CarrylessPart { Low => 0, High => 1, Reversed => 2, Full => 3 });

emit_unit_enum!(CmpKind {
    Eq => 0, Ne => 1, Lt => 2, Le => 3,
    Gt => 4, Ge => 5,
});

emit_unit_enum!(CrcPolynomial { Ieee => 0, Castagnoli => 1 });

emit_unit_enum!(FenceKind {
    Full => 0, Acquire => 1, Release => 2, AcqRel => 3,
    SeqCst => 4, Loads => 5, Stores => 6,
});

emit_unit_enum!(FpuControlKind {
    LoadControlWord => 0, StoreControlWord => 1, StoreStatusWord => 2, LoadEnvironment => 3,
    StoreEnvironment => 4, Save => 5, Restore => 6, SaveExtended => 7,
    RestoreExtended => 8, ClearExceptions => 9, DecrementStackTop => 10, IncrementStackTop => 11,
    FreeRegister => 12, NoOp => 13, Wait => 14, Initialize => 15,
    EmptyMmxState => 16, LoadMxcsr => 17, StoreMxcsr => 18, SaveExtendedMasked => 19,
    SaveExtendedCompact => 20, SaveExtendedOptimized => 21, SaveExtendedSupervisor => 22, RestoreExtendedMasked => 23,
    RestoreExtendedSupervisor => 24, FreeRegisterPop => 25, StoreEnvironmentShort => 26, LoadEnvironmentShort => 27,
    SaveShort => 28, RestoreShort => 29,
});

emit_unit_enum!(HardwareEngineOp {
    RandomStore => 0, CipherEcb => 1, CipherCbc => 2, CipherCtr => 3,
    CipherCfb => 4, CipherOfb => 5, HashSha1 => 6, HashSha256 => 7,
    HashSha512 => 8, MontgomeryMultiply => 9, CounterModeEncrypt => 10, CounterModeHash => 11,
});

emit_unit_enum!(HintOp {
    NoOperation => 0, SpinWait => 1, IndirectBranchLandingPad => 2, LabelledLandingPad => 3,
    WaitForEvent => 4, WaitForEventTimed => 5, WaitForEventBounded => 6, SendEvent => 7,
    SendEventLocal => 8, Prefetch => 9, PrefetchForWrite => 10, PrefetchInstruction => 11,
    PrefetchNonTemporal => 12, PrefetchVector => 13, DataGatheringHint => 14, ProfilingSynchronizationBarrier => 15,
    ExecutionHazardBarrier => 16, DebugHint => 17, ConditionalExecutionBlock => 18, GenericHint => 19,
    NonTemporalLocality => 20,
});

emit_unit_enum!(ThreadContextOp { Fork => 0, Yield => 1 });

emit_unit_enum!(HypervisorOp {
    HypervisorCall => 0, SecureMonitorCall => 1, GuestEnter => 2, GuestExit => 3,
    VirtualizationEnter => 4, VirtualizationLeave => 5, ControlBlockLoad => 6, ControlBlockStore => 7,
    ControlBlockClear => 8, ControlBlockRead => 9, ControlBlockWrite => 10, VirtualizationFunction => 11,
    GlobalInterruptEnable => 12, GlobalInterruptDisable => 13, SecureInitialize => 14, EnclaveOperation => 15,
    EnclaveReturn => 16, TrustedModuleCall => 17, TrustedModuleReturn => 18, TrustedModuleOperation => 19,
    SemihostingCall => 20,
});

emit_unit_enum!(InterruptReturnOp {
    ExceptionReturn => 0, AuthenticatedExceptionReturn => 1, MachineTrapReturn => 2, SupervisorTrapReturn => 3,
    UserTrapReturn => 4, NmiTrapReturn => 5, DebugReturn => 6,
});

emit_unit_enum!(MachineStateOp {
    LoadGlobalDescriptorTable => 0, StoreGlobalDescriptorTable => 1, LoadInterruptDescriptorTable => 2, StoreInterruptDescriptorTable => 3,
    LoadLocalDescriptorTable => 4, StoreLocalDescriptorTable => 5, LoadTaskRegister => 6, StoreTaskRegister => 7,
    LoadMachineStatusWord => 8, StoreMachineStatusWord => 9, ClearTaskSwitched => 10, ReadAccessRights => 11,
    ReadSegmentLimit => 12, VerifySegmentReadable => 13, VerifySegmentWritable => 14, AdjustRequestedPrivilege => 15,
    LoadFarPointerDs => 16, LoadFarPointerEs => 17, LoadFarPointerFs => 18, LoadFarPointerGs => 19,
    LoadFarPointerSs => 20, ReadFsBase => 21, WriteFsBase => 22, ReadGsBase => 23,
    WriteGsBase => 24, SwapGsBase => 25, LoadKernelGsBase => 26, PortIn => 27,
    PortOut => 28, PortInStringByte => 29, PortInStringWord => 30, PortInStringDword => 31,
    PortOutStringByte => 32, PortOutStringWord => 33, PortOutStringDword => 34, ShadowStackIncrementDword => 35,
    ShadowStackIncrementQword => 36, ShadowStackReadDword => 37, ShadowStackReadQword => 38, ShadowStackWriteDword => 39,
    ShadowStackWriteQword => 40, ShadowStackWriteUserDword => 41, ShadowStackWriteUserQword => 42, ShadowStackMarkBusy => 43,
    ShadowStackClearBusy => 44, ShadowStackRestore => 45, ShadowStackSavePrevious => 46, ShadowStackPush => 47,
    ShadowStackPopCheck => 48, ShadowStackSwapDword => 49, ShadowStackSwapQword => 50, BoundTableLoad => 51,
    BoundTableStore => 52, UserInterruptDisable => 53, UserInterruptEnable => 54, UserInterruptTest => 55,
    UserInterruptReturn => 56, UserInterruptSend => 57, Halt => 58, MonitorAddress => 59,
    MonitorAddressExtended => 60, MonitorAddressUser => 61, MonitorWait => 62, MonitorWaitTimed => 63,
    MonitorWaitUser => 64, TimedPause => 65, ReadProtectionKeyRights => 66, WriteProtectionKeyRights => 67,
    ReadProcessorId => 68, ReadProcessorPower => 69, ReadMsrList => 70, WriteMsrList => 71,
    WriteMsrNonSerializing => 72, KeyLockerLoadInternalKey => 73, KeyLockerEncodeKey128 => 74, KeyLockerEncodeKey256 => 75,
    PlatformConfigure => 76, PlatformBindKey => 77, PlatformSmashPage => 78, PlatformValidatePage => 79,
    ReverseMapAdjust => 80, ReverseMapQuery => 81, ReverseMapUpdate => 82, HistoryReset => 83,
    DirectStoreWord => 84, DirectStoreBlock => 85, EnqueueCommand => 86, EnqueueCommandSupervisor => 87,
    TraceWrite => 88, ResumeFromSystemManagement => 89, ProfilingLoadControlBlock => 90, ProfilingStoreControlBlock => 91,
    ProfilingInsertValue => 92, ProfilingInsertRecord => 93, VendorAlternateInstruction => 94, VendorBranchBuffer0Reset => 95,
    VendorBranchBuffer1Reset => 96, VendorCpuRead => 97, VendorCpuWrite => 98, VendorDebugInterrupt => 99,
    VendorSoftwareSmi => 100, VendorRoundToNearestInteger => 101, VendorInsertBitString => 102, VendorExtractBitString => 103,
    VendorLoadAllRegisters => 104, VendorStoreAllRegisters => 105, VendorReadModelRegister => 106, VendorReadShadowRegister => 107,
    VendorWriteShadowRegister => 108, VendorReadDebugRegister => 109, VendorWriteDebugRegister => 110, VendorRestoreDataSegment => 111,
    VendorSaveDataSegment => 112, VendorRestoreLocalDescriptor => 113, VendorSaveLocalDescriptor => 114, VendorRestoreTaskState => 115,
    VendorSaveTaskState => 116, VendorSetProtectedFlat => 117, VendorUnprivilegedMove => 118, VendorUndocumented => 119,
    ProcessorStateChange => 120, SetEndianness => 121, SetPrivilegedAccessNever => 122, SecureGateway => 123,
    StoreReturnStateDecrementAfter => 124, StoreReturnStateDecrementBefore => 125, StoreReturnStateIncrementAfter => 126, StoreReturnStateIncrementBefore => 127,
    TestTarget => 128, TestTargetAlternate => 129, TestTargetAlternateUnprivileged => 130, TestTargetUnprivileged => 131,
    AddressTranslate => 132, BranchRecordBuffer => 133, DebugChangeStateEl1 => 134, DebugChangeStateEl2 => 135,
    DebugChangeStateEl3 => 136, DebugRestoreState => 137, StreamingModeStart => 138, StreamingModeStop => 139,
    SystemInstruction => 140, SystemInstructionRead => 141, InterruptDisable => 142, InterruptEnable => 143,
    WaitForInterrupt => 144, WaitForInterruptTimed => 145, ControlTransferRecordsClear => 146, WriteVectorConfiguration => 147,
    WriteVectorProgress => 148, ControlFlowPredictionRestrict => 149, CachePrefetchPredictionRestrict => 150, DataValuePredictionRestrict => 151,
    OtherSpeculationClear => 152, PhysicalAddressSpaceChange => 153, InterruptControllerOperation => 154, InterruptControllerRead => 155,
    InterruptControllerBarrier => 156, TraceInstrumentation => 157,
});

impl<T: Target> Emit<T> for AccessQualifiers {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            address_space,
            permission,
            locality,
            volatile,
            alignment,
            required,
        } = self;
        Emit::emit(&address_space.map(NonZeroU16::get), writer)?;
        Emit::emit(permission, writer)?;
        Emit::emit(locality, writer)?;
        Emit::emit(volatile, writer)?;
        Emit::emit(&alignment.map(|bytes| bytes.get()), writer)?;
        Emit::emit(&required.map(|bytes| bytes.get()), writer)
    }
}

emit_unit_enum!(MemoryTagKind { Random => 0, Add => 1 });

impl<T: Target> Emit<T> for NativeInstructionMetadata {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            architecture,
            address,
            raw_bytes,
        } = self;
        Emit::emit(architecture, writer)?;
        Emit::emit(address, writer)?;
        Emit::emit(raw_bytes, writer)?;
        Ok(())
    }
}

emit_unit_enum!(PacKind {
    Sign => 0, Authenticate => 1, Strip => 2, GenericMac => 3,
    SignDiversified => 4, AuthenticateDiversified => 5,
});

impl<T: Target> Emit<T> for RuntimeValueKind {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Unspecified => Emit::emit(&2u16, writer),
            Self::ExceptionObject => {
                Emit::emit(&0u16, writer)?;
                Ok(())
            }
            Self::HandlerEntry => {
                Emit::emit(&1u16, writer)?;
                Ok(())
            }
        }
    }
}

emit_unit_enum!(ScalarCipherKind {
    Aes32EncryptByte => 0, Aes32EncryptByteMix => 1, Aes32DecryptByte => 2, Aes32DecryptByteMix => 3,
    Aes64EncryptHalf => 4, Aes64EncryptHalfMix => 5, Aes64DecryptHalf => 6, Aes64DecryptHalfMix => 7,
    Aes64InverseMix => 8, Aes64KeyStep1 => 9, Aes64KeyStep2 => 10, Sm4EncryptByte => 11,
    Sm4KeyByte => 12,
});

emit_unit_enum!(SysRegOp {
    ReadSystemRegister => 0, ReadModelSpecific => 1, WriteModelSpecific => 2, ReadExtendedControl => 3,
    WriteExtendedControl => 4, ReadControlRegister => 5, WriteControlRegister => 6, ReadDebugRegister => 7,
    WriteDebugRegister => 8, WriteSystemRegister => 9, ReadSystemRegisterPair => 10, WriteSystemRegisterPair => 11,
    CoprocessorOperation => 12, CoprocessorLoad => 13, CoprocessorStore => 14, ExchangeSystemRegister => 15,
    SetSystemRegisterBits => 16, ClearSystemRegisterBits => 17, WriteMultiplier => 18, WriteMultiplierProduct => 19,
});

impl<T: Target> Emit<T> for SystemOpKind {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::CpuId => {
                Emit::emit(&0u16, writer)?;
                Ok(())
            }
            Self::Timestamp { aux } => {
                Emit::emit(&1u16, writer)?;
                Emit::emit(aux, writer)?;
                Ok(())
            }
            Self::ReadPerfCounter => {
                Emit::emit(&2u16, writer)?;
                Ok(())
            }
            Self::ControlRegister(field_0) => {
                Emit::emit(&3u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::SystemCall => {
                Emit::emit(&4u16, writer)?;
                Ok(())
            }
            Self::SystemReturn => {
                Emit::emit(&5u16, writer)?;
                Ok(())
            }
            Self::Trap { op, vector } => {
                Emit::emit(&6u16, writer)?;
                Emit::emit(op, writer)?;
                Emit::emit(vector, writer)?;
                Ok(())
            }
            Self::InterruptReturn(field_0) => {
                Emit::emit(&7u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::CacheMaintenance(field_0) => {
                Emit::emit(&8u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::TlbMaintenance(field_0) => {
                Emit::emit(&9u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::Barrier(field_0) => {
                Emit::emit(&10u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::MachineState(field_0) => {
                Emit::emit(&11u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::Hypervisor(field_0) => {
                Emit::emit(&12u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::HardwareEngine(field_0) => {
                Emit::emit(&13u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::Transaction(field_0) => {
                Emit::emit(&14u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::Hint(field_0) => {
                Emit::emit(&15u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
            Self::ThreadContext(field_0) => {
                Emit::emit(&16u16, writer)?;
                Emit::emit(field_0, writer)?;
                Ok(())
            }
        }
    }
}

emit_unit_enum!(SystemTransactionKind {
    Start => 0, Commit => 1, Cancel => 2, Test => 3,
    ResumeLoadTracking => 4, SuspendLoadTracking => 5,
});

emit_unit_enum!(TlbMaintenanceOp {
    InvalidatePage => 0, InvalidatePageGuest => 1, InvalidatePageBroadcast => 2, InvalidateByContext => 3,
    InvalidateNestedMapping => 4, Synchronize => 5, WriteEntryIndexed => 6, WriteEntryRandom => 7,
    ReadEntry => 8, Probe => 9, SynchronizeGuest => 10, SynchronizeNested => 11,
    InvalidateUnordered => 12, InvalidateGuestUnordered => 13, InvalidateNestedUnordered => 14, OrderBeforeInvalidation => 15,
    OrderAfterInvalidation => 16, InvalidateSetByContext => 17, InvalidateSet => 18, ProbeGuest => 19,
    ReadEntryGuest => 20, WriteEntryIndexedGuest => 21, WriteEntryRandomGuest => 22, InvalidateSetByContextGuest => 23,
    InvalidateSetGuest => 24,
});

emit_unit_enum!(TrapOp {
    SoftwareInterrupt => 0, OverflowTrap => 1, BoundsCheck => 2, BoundsLower => 3,
    BoundsUpper => 4, TrapIfEqual => 5, TrapIfNotEqual => 6, TrapIfLess => 7,
    TrapIfLessUnsigned => 8, TrapIfGreaterOrEqual => 9, TrapIfGreaterOrEqualUnsigned => 10, TrapIfGreater => 11,
    TrapIfGreaterUnsigned => 12, TrapIfLessOrEqual => 13, TrapIfLessOrEqualUnsigned => 14,
});

impl<T: Target> Emit<T> for Locality {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        match self {
            Self::Temporal => Emit::emit(&0u16, writer),
            Self::NonTemporal => Emit::emit(&1u16, writer),
        }
    }
}

emit_unit_enum!(FloatFunctionKind {
    Sin => 0, Cos => 1, SinCos => 2, Tan => 3,
    Atan => 4, Exp2m1 => 5, Ylog2 => 6, Ylog2p1 => 7,
    Rem => 8, Rem1 => 9, Scale => 10, Extract => 11,
});

impl<T: Target, K: Emit<T>> Emit<T> for KindedVecData<K> {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            kind,
            outputs,
            inputs,
        } = self;
        Emit::emit(kind, writer)?;
        Emit::emit(outputs, writer)?;
        Emit::emit(inputs, writer)?;
        Ok(())
    }
}

impl<T: Target, K: Emit<T>> Emit<T> for NativeKindedData<K> {
    fn emit<S: ContentSink<T> + ?Sized>(
        &self,
        writer: &mut ContentWriter<'_, T, S>,
    ) -> Result<(), S::Error> {
        let Self {
            kind,
            mnemonic,
            metadata,
            outputs,
            inputs,
        } = self;
        Emit::emit(kind, writer)?;
        Emit::emit(mnemonic, writer)?;
        Emit::emit(metadata, writer)?;
        Emit::emit(outputs, writer)?;
        Emit::emit(inputs, writer)?;
        Ok(())
    }
}
