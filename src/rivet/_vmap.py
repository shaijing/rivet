"""Map a Rust tensor transform over selected input axes."""

from types import FunctionType, MethodDescriptorType

from ._rivet import Expr, Program, Tensor, _ProgramVmap, _Vmap


def vmap(f, in_axes=0, out_axes=0, *, randomness="error", strategy="auto"):
    """Map f over a common batch size, stacking tensor outputs along out_axes.

    Use None for shared inputs. Keyword arguments are shared across lanes.
    A Program or a call inside make_ir or jit uses whole-array batching.
    For ordinary calls on concrete inputs, "auto" preserves eager lane
    callbacks and the "same", "different" and "split" random policies.

    Use strategy="program" for a pure callable that accepts Expr inputs.
    Each call traces one lane from its shape, including for empty batches.
    Program batching accepts nested output axes and out_axes=None for
    shared outputs. Random draws and data-dependent Python branches are
    rejected while tracing. A failed trace is never retried eagerly.
    """
    if not callable(f):
        raise TypeError("vmap expects a callable")
    # Preserve an explicitly selected whole-array transform through
    # vmap(vmap(...)), including the vmap(Program) shorthand.
    if (
        strategy == "auto"
        and isinstance(f, FunctionType)
        and f.__dict__.get("_rivet_program_vmap") is True
    ):
        strategy = "program"
    mapping = _ProgramVmap(in_axes, out_axes, randomness, strategy)
    eager = None
    if (
        strategy == "auto"
        and not isinstance(f, Program)
        and (
            type(out_axes) is int
            or isinstance(out_axes, (tuple, list))
            and all(type(i) is int for i in out_axes)
        )
    ):
        eager = _Vmap(in_axes, out_axes, randomness)

    # A Tensor method descriptor checks the receiver type before dispatch.
    # Use its Expr counterpart only when asking Rust to trace a lane.
    traced = f
    if isinstance(f, MethodDescriptorType) and f.__objclass__ is Tensor:
        traced = getattr(Expr, f.__name__, f)

    def positional(*values):
        return traced(*values[:-1], **values[-1])

    def evaluate(*args, **kwargs):
        if kwargs and isinstance(f, Program):
            raise TypeError("Program inputs are positional")
        result = mapping.apply(positional if kwargs else traced, args, kwargs)
        if result is not NotImplemented:
            return result
        if eager is None:
            raise TypeError(
                "structured or shared output axes require strategy='program'"
            )
        return eager.apply(f, args, kwargs)

    evaluate._rivet_program_vmap = strategy == "program" or isinstance(f, Program)
    return evaluate
