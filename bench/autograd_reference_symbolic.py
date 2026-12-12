"""Verify index, boolean, stopped and disconnected slots against JAX x64."""

import jax
import jax.numpy as jnp
import numpy as np

from rivet import Tensor
from rivet.autograd import Tangent, linearize_symbolic


def main():
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    x = np.array([1.0, -2.0, 0.25])
    ids = np.array([2, 0, 2], dtype=np.int64)
    mask = np.array([True, False, True])
    d = np.array([-0.75, 1.5, 0.5])

    def ref(t, i, m, unused):
        return jnp.where(m, t[i], jax.lax.stop_gradient(t)), i, m

    def fun(t, i, m, unused):
        return m.where_cond(t.index_select(i, 0), t.detach()), i, m

    float0 = np.zeros(ids.shape, dtype=jax.dtypes.float0)
    args = tuple(map(jnp.asarray, (x, ids, mask, x)))
    y, dy = jax.jvp(ref, args, (jnp.asarray(d), float0, float0, jnp.asarray(x)))
    _, pull = jax.vjp(ref, *args)
    dx = pull((jnp.asarray(d), float0, float0))
    t, i, m, v = map(Tensor.from_numpy, (x, ids, mask.astype(np.uint8), d))
    result, lin = linearize_symbolic(fun, t, i, m, t)
    direction = lin(v, Tangent.NoTangent, Tangent.NoTangent, t)
    gradient = lin.transpose((v, Tangent.NoTangent, Tangent.NoTangent))
    for expected, actual in ((y, result), (dy, direction), (dx, gradient)):
        np.testing.assert_array_equal(actual[0].numpy(), expected[0], strict=True)
    for slot in (1, 2):
        assert dy[slot].dtype == dx[slot].dtype == jax.dtypes.float0
        assert direction[slot] is gradient[slot] is Tangent.NoTangent
    assert gradient[3] is Tangent.Unused
    np.testing.assert_array_equal(dx[3], np.zeros_like(x))
    assert lin(Tangent.Zero, Tangent.NoTangent, Tangent.NoTangent, t)[0] is Tangent.Zero
    print("JAX", jax.__version__, "JVP", dy[0], "VJP", dx[0], "float0", float0.dtype)


if __name__ == "__main__":
    main()
