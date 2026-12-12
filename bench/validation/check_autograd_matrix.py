"""Generate device declarations and execute signature-specific SSA probes.

The catalogue comes from the same Rust macro as BackendOp. Missing probe
entries or unexpected fallback fail verification. Each staged probe must pass independently against JAX.
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import jax.scipy.special as sp
import numpy as np

from rivet import Tensor
from rivet.autograd import PrimitiveRegistry, TensorSpec, cond, make_ir, switch

REPORT = Path(__file__).resolve().parents[2] / "docs/autograd/operator_matrix.md"


def cases(dtype):
    other = "float64" if dtype == "float32" else "float32"
    for name in ["sin", "cos", "log", "exp", "tanh", "sqrt"]:
        yield name, lambda x, n=name: getattr(x, n)(), getattr(jnp, name)
    for name in ["erf", "erfc", "erfinv", "gamma", "lgamma", "digamma", "log_ndtr"]:
        yield (
            name,
            lambda x, n=name: getattr(x, n)(),
            getattr(sp, "gammaln" if name == "lgamma" else name),
        )
    yield "polygamma", lambda x: x.polygamma(2), lambda x: sp.polygamma(2, x)
    yield "beta", lambda x: x.beta(x), lambda x: sp.beta(x, x)
    yield "betainc", lambda x: x.betainc(2.5, 3.0), lambda x: sp.betainc(2.5, 3.0, x)
    yield "zeta", lambda x: x.zeta(2.5), lambda x: sp.zeta(2.5, x)
    yield "sigmoid", lambda x: x.sigmoid(), jax.nn.sigmoid
    yield "neg", lambda x: -x, jnp.negative
    yield "cast", lambda x: x.astype(other), lambda x: x.astype(other)
    yield "powf", lambda x: x.powf(1.5), lambda x: x**1.5
    for name in ["add", "sub", "mul", "div", "pow", "atan2", "hypot", "matmul"]:
        rhs = np.array([[1.1, 0.8], [0.4, 1.4]], dtype=dtype)
        tensor_rhs = Tensor.from_numpy(rhs)
        op = {
            "sub": "subtract",
            "mul": "multiply",
            "div": "divide",
            "pow": "power",
        }.get(name, name)
        yield (
            name,
            lambda x, n=name, b=tensor_rhs: getattr(x, n)(b),
            lambda x, n=op, b=rhs: getattr(jnp, n)(x, b),
        )
    yield "sum", lambda x: x.sum(1), lambda x: x.sum(1)
    yield "mean", lambda x: x.mean(0), lambda x: x.mean(0)
    yield "reshape", lambda x: x.reshape((4,)), lambda x: x.reshape((4,))
    yield "permute", lambda x: x.permute((1, 0)), lambda x: x.T
    yield (
        "broadcast_as",
        lambda x: x.broadcast_as((3, 2, 2)),
        lambda x: jnp.broadcast_to(x, (3, 2, 2)),
    )
    yield "stop_gradient", lambda x: x.stop_gradient(), jax.lax.stop_gradient
    ids = Tensor([1, 1], dtype="int64")
    dense = Tensor([[1, 1], [0, 1]], dtype="int64")
    cols = jnp.array([[1, 1], [0, 1]])
    rows = jnp.arange(2)[:, None]
    yield (
        "index_select",
        lambda x: x.index_select(ids, 1),
        lambda x: x[:, jnp.array([1, 1])],
    )
    yield "gather", lambda x: x.gather(dense, 1), lambda x: x[rows, cols]
    yield (
        "index_add",
        lambda x: x.index_add(ids, x, 1),
        lambda x: x.at[:, jnp.array([1, 1])].add(x),
    )
    yield (
        "scatter_add",
        lambda x: x.scatter_add(dense, x, 1),
        lambda x: x.at[rows, cols].add(x),
    )
    yield (
        "cond",
        lambda x: cond(x.sum(), lambda t: t.square(), lambda t: -t, x),
        lambda x: x**2,
    )
    yield (
        "switch",
        lambda x: switch(x.scalar(1), [lambda t: -t, lambda t: t.square()], x),
        lambda x: x**2,
    )


def probe(registry, dtype, name, fn, ref):
    base = np.array([[0.6, 0.9], [1.2, 1.5]], dtype=dtype)
    if name in ("betainc", "erfinv"):
        base *= 0.5
    delta = np.array([[0.8, -0.1], [0.7, 0.2]], dtype=dtype)
    x, d = map(Tensor.from_numpy, (base, delta))
    a, b = map(jnp.asarray, (base, delta))
    tol = 3e-5 if dtype == "float32" or name == "cast" else 1e-11

    def check(actual, expected):
        assert np.isfinite(actual.numpy()).all() and np.isfinite(expected).all()
        np.testing.assert_allclose(
            actual.numpy(),
            np.asarray(expected),
            rtol=tol,
            atol=tol,
            strict=True,
            err_msg=f"{dtype} {name}",
        )

    p = make_ir(fn, x)
    key = registry.register(name, 1, p)
    for transform in ("execute", "jvp", "vjp", "linearize", "vmap"):
        answer = registry.query(key, [TensorSpec.of(x)], transform)
        assert answer.supported, (name, transform, answer.restriction)
    assert not registry.query(key, [TensorSpec(())]).supported
    p.validate()
    y, dy = jax.jvp(ref, (a,), (b,))
    primal, push = p.linearize()(x)
    check(p(x), y)
    check(primal, y)
    check(push(d), dy)
    check(push.transpose().transpose()(d), dy)
    check(p.jvp()(x, d)[1], dy)
    cot = jnp.asarray(np.random.default_rng(831).normal(size=y.shape), dtype=y.dtype)
    seed = Tensor.from_numpy(np.asarray(cot).copy())
    grad = jax.vjp(ref, a)[1](cot)[0]
    check(p.vjp()(x, seed)[0], grad)
    check(push.transpose()(seed)[0], grad)
    with np.testing.assert_raises_regex(ValueError, "shape mismatch"):
        p.vjp()(x, Tensor.ones((19,), dtype=primal.dtype))
    stacked = np.stack([base, base + delta / 10])
    check(p.vmap(2)(Tensor.from_numpy(stacked)), jax.vmap(ref)(jnp.asarray(stacked)))
    # Repeated directional derivatives avoid materializing a dense Jacobian.
    for _ in range(3):
        tangent = p.jvp()
        p = make_ir(lambda t, op=tangent: op(t, d)[1], x)
        ref = directional(ref, b)
        check(p(x), ref(a))


def directional(fn, direction):
    return lambda x: jax.jvp(fn, (x,), (direction,))[1]


def report():
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    if not __debug__:
        raise RuntimeError("Run the matrix without -O")
    # Run test fixtures in isolation, including their normal pytest imports.
    runner = REPORT.parents[2] / "tests/autograd/validation/autograd_backend_matrix.py"
    measured = json.loads(subprocess.check_output([sys.executable, str(runner)]))
    assert measured["float32"] == measured["float64"]
    eager = measured["float64"]
    reverse = sum(eager.values())
    rows = {}
    for dtype in ["float32", "float64"]:
        registry = PrimitiveRegistry()
        for order in (1, 2, 3):
            for name, forward, derivative in registry.backend_capabilities(
                dtype, order=order
            ):
                flags = rows.setdefault(name, {}).setdefault(dtype, [])
                if not flags:
                    flags.append(forward)
                flags.append(derivative)
        for name, fn, ref in cases(dtype):
            try:
                probe(registry, dtype, name, fn, ref)
            except Exception as exc:
                exc.add_note(f"{dtype}/{name}")
                raise
        for key in registry.extensions:
            rows.setdefault(key.name, {}).setdefault(dtype, []).append("tested")
    lines = [
        "# CPU 算子差距表",
        "",
        "由 bench/validation/check_autograd_matrix.py 从 Rust 注册表生成。设备列依次为前向和一、二、三阶反向的能力声明。✓ 表示已声明，× 表示未声明，— 表示该名称没有设备条目。",
        "",
        (
            f"[CPU 实测](../../tests/autograd/validation/autograd_backend_matrix.py)覆盖 {len(eager)} 个设备条目。"
            f"其中 {reverse} 个 D 签名在 F32 和 F64 下执行主值、JVP、VJP、两样本 eager vmap、二三阶和错误种子拒绝。"
            "使用种子 428、831，核对跨精度主值、JVP 和 VJP 全部分量，并以 F64 逐分量中心差分核对两个方向的导数。"
            "另检查正反向内积、显式堆叠和立方和损失沿直线的一至三阶导数。要求正反向结果一致且非零，F64 另与上一阶的中心差分比较。"
            "直接线性化要求局部转置列表为空、基向量行数为零。eager vmap 使用公开的逐样本回调语义。"
        ),
        "",
        (
            f"另有 {len(eager) - reverse} 个 F 条目只验证主值，包括以整数或掩码作为输入的操作和固定种子随机重放。"
            "取整、符号和余数等九项另验证 JVP 明确拒绝。"
            "各行按公开调用签名记分。内部别名和形状变体通过相应公开表达式验证，未追踪设备内部分派。"
            "分解和多输出操作只选受测分量，分位数按约定输出 F64。"
        ),
        "",
        (
            "SSA 列的 ✓ 表示两种精度下，选定签名的主值、直接线性化、双转置、JVP、非均匀种子 VJP、vmap 及一至三阶方向导数均通过 JAX CPU 对照，并拒绝错误种子。空白表示没有该脚本的 SSA 执行证据。"
            "核对命令为 `python bench/validation/check_autograd_matrix.py --check`，依赖 pytest、NumPy 和 [JAX 参考环境](jax_inventory.md)。"
        ),
        "",
        "| 操作 | F32 | F64 | CPU 实测 | SSA |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, by_type in sorted(rows.items()):
        flags = []
        tested = True
        for values in by_type.values():
            tested &= values[-1] == "tested"
            flags.append(
                "".join("✓" if v else "×" for v in values if isinstance(v, bool)) or "—"
            )
        assert len(flags) == 2
        evidence = ("D" if eager[name] else "F") if name in eager else "—"
        lines.append(
            f"| `{name}` | {flags[0]} | {flags[1]} | {evidence} | {'✓' if tested else ''} |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    content = report()
    if args.check:
        if content != REPORT.read_text():
            raise SystemExit(
                "Regenerate the operator matrix with bench/validation/check_autograd_matrix.py"
            )
    else:
        REPORT.write_text(content)
    print(
        f"Verified {content.count('| ✓ |')} SSA cases at both precisions with JAX {jax.__version__}"
    )
