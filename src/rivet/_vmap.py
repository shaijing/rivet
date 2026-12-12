"""Map a Rust tensor transform over selected input axes."""

from ._rivet import _Vmap


def vmap(f, in_axes=0, out_axes=0, *, randomness="error"):
    """Map f over a common batch size, stacking tensor outputs along out_axes.

    Use None for shared inputs. Keyword arguments pass through unchanged.
    Rivet random draws require randomness="same" or "different" ("split").
    """
    if not callable(f):
        raise TypeError("vmap expects a callable")
    transform = _Vmap(in_axes, out_axes, randomness)

    def evaluate(*args, **kwargs):
        return transform.apply(f, args, kwargs)

    return evaluate
