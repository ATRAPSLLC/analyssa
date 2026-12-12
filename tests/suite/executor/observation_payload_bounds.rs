//! Borrowed output admission counts actual observations without copying their payloads.

use std::cell::Cell;

use analyssa::{
    Error, Result,
    analysis::{
        VerifyLevel,
        context::AnalysisContext,
        execution::{
            CallModel, CallResolver, CodeRelifter, EdgeByteRequest, EdgeObservationPlan,
            EdgeRequestLimits, EdgeSite, ModelCall, ObservationSizeRefusal, ProcessEnvironment,
            StaticExecution,
        },
        image::Mutability,
    },
    ir::{
        Callee,
        function::{SsaDefSpec, SsaFunction, SsaFunctionBuilder},
        ops::CmpKind,
        value::ConstValue,
        variable::{DefSite, SsaVarId, VariableOrigin},
    },
    testing::{BytesImage, MACHINE, MockTarget, MockType},
};

fn cells() -> BytesImage {
    BytesImage::new()
        .with_unread_span(0x1000, 3, Mutability::Writable)
        .with_number_offset(0)
}

struct Host<'a> {
    body: &'a SsaFunction<MockTarget>,
}
impl CallResolver<MockTarget> for Host<'_> {
    fn body(&self, method: &u32) -> Option<&SsaFunction<MockTarget>> {
        (*method == 1).then_some(self.body)
    }

    fn model(&self, method: &u32) -> Option<&dyn CallModel<MockTarget>> {
        (*method == 9).then_some(self)
    }
}

impl ProcessEnvironment<MockTarget> for Host<'_> {}

impl CodeRelifter<MockTarget> for Host<'_> {}
impl CallModel<MockTarget> for Host<'_> {
    fn call(&self, _: &mut ModelCall<'_, MockTarget>) {}
}

fn body() -> Result<(SsaFunction<MockTarget>, SsaVarId)> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let pointer = builder.in_block(0, |block| {
        let pointer = block.const_value(
            SsaDefSpec::tmp(MockType::Ptr),
            ConstValue::NativeUInt(0x1000),
        )?;
        let byte = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(0x61))?;
        let count = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(3))?;
        block.const_value(
            SsaDefSpec::tmp(MockType::Unknown),
            ConstValue::DecryptedString("decoded".into()),
        )?;
        block.init_blk(pointer, byte, count, None)?;
        block.jump(1)?;
        Ok(pointer)
    })?;
    builder.in_block(1, |block| {
        block.call_void(Callee::Direct(9), vec![pointer])?;
        block.ret(None)
    })?;
    Ok((builder.finish_verified(VerifyLevel::Full)?, pointer))
}

fn plan(
    body: &SsaFunction<MockTarget>,
    pointer: SsaVarId,
) -> Result<EdgeObservationPlan<'_, MockTarget>> {
    EdgeObservationPlan::new(
        &[EdgeByteRequest {
            body,
            site: EdgeSite::of(body, 0, 1)?,
            pointer,
            maximum_bytes: 3,
        }],
        MACHINE.ptr_size,
        EdgeRequestLimits {
            sites: 1,
            requests: 1,
        },
    )
}

/// **An edge observed after paths met shows what it observes.** The root
/// fills three bytes at `0x1000` through a pointer and goes one of two ways
/// on an argument nobody knows; the ways meet, where the run joins their
/// states and each forgets what nothing reads of it again, and the edge out
/// of the meeting is observed through the pointer. No instruction reads the
/// pointer past the fill: the observation does, so the pointer stays, and
/// the edge shows the three bytes. The oracle is the program.
#[test]
fn an_edge_observed_after_paths_met_shows_what_it_observes() -> Result<()> {
    let mut builder = SsaFunctionBuilder::new(0, 0);
    let argument = builder.function_mut().create_variable(
        VariableOrigin::Argument(0),
        0,
        DefSite::entry(),
        MockType::U64,
    );
    let pointer = builder.in_block(0, |block| {
        let pointer = block.const_value(
            SsaDefSpec::tmp(MockType::Ptr),
            ConstValue::NativeUInt(0x1000),
        )?;
        let byte = block.const_value(SsaDefSpec::tmp(MockType::U8), ConstValue::U8(0x61))?;
        let count = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(3))?;
        block.init_blk(pointer, byte, count, None)?;
        let zero = block.const_value(SsaDefSpec::tmp(MockType::U64), ConstValue::U64(0))?;
        block.branch_cmp(argument, zero, CmpKind::Eq, false, 1, 2)?;
        Ok(pointer)
    })?;
    for way in [1, 2] {
        builder.in_block(way, |block| block.jump(3))?;
    }
    builder.in_block(3, |block| block.jump(4))?;
    builder.in_block(4, |block| block.ret(None))?;
    let body = builder.finish_verified(VerifyLevel::Full)?;
    let plan = EdgeObservationPlan::new(
        &[EdgeByteRequest {
            body: &body,
            site: EdgeSite::of(&body, 3, 4)?,
            pointer,
            maximum_bytes: 3,
        }],
        MACHINE.ptr_size,
        EdgeRequestLimits {
            sites: 1,
            requests: 1,
        },
    )?;
    let host = Host { body: &body };
    let image = cells();
    let context = AnalysisContext::new(MACHINE).with_image(&image);
    let mut facts = StaticExecution::new(&body, &context)
        .with_host(&host)
        .with_edge_observations(&plan, 3)
        .run();
    assert!(facts.is_complete());
    let shown: Vec<Vec<u8>> = facts
        .take_edges()
        .into_iter()
        .flat_map(|edge| edge.prefixes)
        .map(|prefix| prefix.bytes)
        .collect();
    assert_eq!(shown, [b"aaa".to_vec()]);
    Ok(())
}

#[test]
fn exact_mixed_count_matches_moved_output_and_preserves_buffers() -> Result<()> {
    let (body, pointer) = body()?;
    let plan = plan(&body, pointer)?;
    let host = Host { body: &body };
    let image = cells();
    let context = AnalysisContext::new(MACHINE).with_image(&image);
    let mut facts = StaticExecution::new(&body, &context)
        .with_host(&host)
        .with_edge_observations(&plan, 3)
        .run();
    assert!(facts.is_complete());
    assert!(!facts.edge_output_exhausted());
    let before = format!("{facts:?}");
    let string_storage = facts
        .constants()
        .into_iter()
        .find_map(|(_, constant)| match constant {
            ConstValue::DecryptedString(text) => Some(text.as_ptr()),
            _ => None,
        })
        .ok_or_else(|| Error::new("string storage"))?;
    let call_storage = facts
        .calls()
        .into_iter()
        .flat_map(|(_, arguments)| arguments)
        .find(|argument| !argument.bytes.is_empty())
        .map(|argument| argument.bytes.as_ptr())
        .ok_or_else(|| Error::new("call storage"))?;
    // Seven string bytes plus three bytes each at edge, call and exit.
    assert_eq!(
        facts.observation_payload_bytes(15, &|| false),
        Err(ObservationSizeRefusal::OutputLimit)
    );
    assert_eq!(facts.observation_payload_bytes(16, &|| false), Ok(16));
    assert_eq!(format!("{facts:?}"), before);
    let polls = Cell::new(0usize);
    let count = || {
        polls.set(polls.get().saturating_add(1));
        false
    };
    assert_eq!(facts.observation_payload_bytes(16, &count), Ok(16));
    let total = polls.get();
    for stop in 1..=total {
        polls.set(0);
        let cancelled = || {
            polls.set(polls.get().saturating_add(1));
            polls.get() == stop
        };
        assert_eq!(
            facts.observation_payload_bytes(16, &cancelled),
            Err(ObservationSizeRefusal::Cancelled)
        );
        assert_eq!(polls.get(), stop);
        assert_eq!(format!("{facts:?}"), before);
    }
    let calls = facts.take_calls();
    let edges = facts.take_edges();
    let writes = facts
        .image_writes_within(16)
        .ok_or_else(|| Error::new("exit writes"))?;
    let constants = facts.take_constants();
    let actual = calls
        .iter()
        .flat_map(|call| &call.arguments)
        .map(|arg| arg.bytes.len())
        .sum::<usize>()
        .saturating_add(
            edges
                .iter()
                .flat_map(|edge| &edge.prefixes)
                .map(|prefix| prefix.bytes.len())
                .sum(),
        )
        .saturating_add(writes.iter().map(|write| write.bytes.len()).sum())
        .saturating_add(
            constants
                .iter()
                .map(|(_, value)| value.payload_bytes())
                .sum(),
        );
    assert_eq!(actual, 16);
    assert_eq!(
        calls
            .iter()
            .flat_map(|call| &call.arguments)
            .find(|arg| !arg.bytes.is_empty())
            .map(|arg| arg.bytes.as_ptr()),
        Some(call_storage)
    );
    assert_eq!(
        constants.iter().find_map(|(_, constant)| match constant {
            ConstValue::DecryptedString(text) => Some(text.as_ptr()),
            _ => None,
        }),
        Some(string_storage)
    );
    Ok(())
}

#[test]
fn child_payload_is_admitted_separately_and_edge_overflow_stays_sticky() -> Result<()> {
    let (body, pointer) = body()?;
    let plan = plan(&body, pointer)?;
    let host = Host { body: &body };
    let image = cells();
    let context = AnalysisContext::new(MACHINE).with_image(&image);
    let mut builder = SsaFunctionBuilder::new(0, 0);
    builder.in_block(0, |block| {
        block.call_void(Callee::Direct(1), vec![])?;
        block.ret(None)
    })?;
    let caller = builder.finish_verified(VerifyLevel::Full)?;
    let facts = StaticExecution::new(&caller, &context)
        .with_host(&host)
        .with_transitive_call_observations(1)
        .with_edge_observations(&plan, 3)
        .run();
    assert!(facts.is_complete());
    assert_eq!(facts.observation_payload_bytes(3, &|| false), Ok(3));
    let child = facts
        .invocations()
        .first()
        .ok_or_else(|| Error::new("child scope"))?;
    assert_eq!(
        child.facts.observation_payload_bytes(15, &|| false),
        Err(ObservationSizeRefusal::OutputLimit)
    );
    assert_eq!(child.facts.observation_payload_bytes(16, &|| false), Ok(16));
    assert_eq!(facts.observation_payload_bytes(3, &|| false), Ok(3));
    let facts = StaticExecution::new(&body, &context)
        .with_host(&host)
        .with_edge_observations(&plan, 2)
        .run();
    assert!(facts.is_complete());
    assert!(facts.edge_output_exhausted());
    assert_eq!(
        facts.observation_payload_bytes(usize::MAX, &|| false),
        Err(ObservationSizeRefusal::OutputLimit)
    );
    assert_eq!(
        facts.observation_payload_bytes(usize::MAX, &|| true),
        Err(ObservationSizeRefusal::Cancelled)
    );
    Ok(())
}
