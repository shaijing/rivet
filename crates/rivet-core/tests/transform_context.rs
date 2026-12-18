use rivet_core::{
    OpId, PrimitiveId, PrimitiveOp, Result, TransformContext as Context, TransformFrame,
    TransformKind::{Jvp, Vjp, Vmap},
    bind,
};

#[test]
fn nested_scopes_keep_distinct_invocation_ids() {
    assert_eq!(Context::with_parent(Context::current), None);
    let outer = Context::scope(Jvp, || {
        let outer = Context::current().expect("outer");
        assert_eq!(outer.kind, Jvp);
        assert_eq!(Context::depth(), 1);
        Context::scope(Jvp, || {
            let inner = Context::current().expect("inner");
            assert_ne!(outer.id, inner.id);
            assert_eq!(Context::depth(), 2);
            Context::with_parent(|| {
                assert_eq!(Context::current(), Some(outer));
                assert_eq!(Context::with_parent(Context::depth), 0);
                let sibling = Context::scope(Vmap, Context::current).expect("sibling");
                assert_ne!(sibling.id, inner.id);
                assert_eq!(sibling.kind, Vmap);
            });
            assert_eq!(Context::current(), Some(inner));
        });
        assert_eq!(Context::current(), Some(outer));
        outer
    });
    assert_eq!(Context::current(), None);
    assert_ne!(
        outer.id,
        Context::scope(Jvp, Context::current).expect("fresh").id
    );
}

#[test]
fn restore_after_errors_and_unwinding() {
    Context::scope(Vjp, || {
        let outer = Context::current();
        let error = Context::scope(Jvp, || Err::<(), _>("failed"));
        assert_eq!(error, Err("failed"));
        assert_eq!(Context::current(), outer);
        let panic = std::panic::catch_unwind(|| {
            Context::with_parent(|| {
                assert_eq!(Context::current(), None);
                Context::scope(Vmap, || panic!("stop"));
            });
        });
        assert!(panic.is_err());
        assert_eq!(Context::current(), outer);
    });
    assert_eq!(Context::depth(), 0);
}

#[test]
fn new_threads_have_independent_stacks_and_distinct_ids() {
    Context::scope(Jvp, || {
        let outer = Context::current().expect("main thread");
        let other = std::thread::spawn(|| {
            assert_eq!(Context::depth(), 0);
            Context::scope(Jvp, Context::current).expect("worker")
        })
        .join()
        .expect("worker returned");
        assert_ne!(outer.id, other.id);
        assert_eq!(Context::current(), Some(outer));
    });
}

#[test]
fn typed_primitive_can_delegate_to_parent_scope() -> Result<()> {
    struct Probe;
    impl PrimitiveId for Probe {
        fn id(&self) -> OpId {
            OpId::Square
        }
    }
    impl PrimitiveOp<(), ()> for Probe {
        type Output = Vec<TransformFrame>;
        fn eager(self, (): (), (): ()) -> Result<Self::Output> {
            let Some(frame) = Context::current() else {
                return Ok(Vec::new());
            };
            let mut frames = Context::with_parent(|| bind(self, (), ()))?;
            frames.push(frame);
            Ok(frames)
        }
    }
    let frames = Context::scope(Vmap, || Context::scope(Jvp, || bind(Probe, (), ())))?;
    assert_eq!(
        frames.iter().map(|f| f.kind).collect::<Vec<_>>(),
        [Vmap, Jvp]
    );
    assert_eq!(Context::depth(), 0);
    Ok(())
}
