"""Audit the public JAX reference envelope and run CPU AD correspondences.

Run from the repo root with the JAX and Rivet wheels installed. --check
compares a deterministic report against the committed scope. --record stores
the machine provenance and numerical errors separately, never in CI output.
"""

import argparse
import hashlib
import importlib
import inspect
import itertools
import json
import os
import platform
import subprocess
from collections import Counter
from pathlib import Path

import jax
import jax.numpy as jnp
import jaxlib
import numpy as np
from jax.extend import core

from rivet import Tensor
from rivet import autograd as ad

if __package__:
    from . import check_autograd_matrix as matrix
    from . import jax_inventory_scope as scope
    from . import jax_transform_checks
else:
    import check_autograd_matrix as matrix
    import jax_inventory_scope as scope
    import jax_transform_checks

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/autograd/jax_inventory.md"
RUN = ROOT / "docs/autograd/results/jax_inventory_cpu.json"
SEED = 121203
DTYPES = ("float32", "float64")
LAX = jax.lax
EQUAL, PARTIAL, MISSING = "等价", "部分支持", "缺失"


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def discover():
    """Use object identity, not equation spelling or registry membership."""
    aliases = {}
    for module in scope.MODULES:
        for attr, obj in sorted(vars(importlib.import_module(module)).items()):
            if not attr.startswith("_") and isinstance(obj, core.Primitive):
                aliases.setdefault(obj, []).append(f"{module}.{attr}")
    primitives = {}
    for obj, exports in aliases.items():
        stem = exports[0].rsplit(".", 1)[-1].removesuffix("_p")
        require(stem not in primitives, f"ambiguous public stem {stem}")
        primitives[stem] = (obj, exports)
    return primitives


def exact(label, found, expected):
    extra = sorted(set(found) - set(expected))
    missing = sorted(set(expected) - set(found))
    require(not extra and not missing, f"{label} added={extra} missing={missing}")


def grouped(rows, status, groups):
    for group, *detail in groups:
        target, reason = detail if len(detail) == 2 else ("—", detail[0])
        for name in group.split():
            require(name not in rows, f"duplicate assessment {name}")
            rows[name] = (status, target, reason)


def transforms():
    # Top-level function review and selected public extension points.
    rows = {name: (PARTIAL, name, note) for name, note in scope.TRANSFORMS.items()}
    rows["remat"] = (PARTIAL, "checkpoint", scope.TRANSFORMS["remat"])
    grouped(rows, PARTIAL, scope.PARTIAL_TRANSFORMS)
    grouped(rows, MISSING, scope.MISSING_TRANSFORMS)
    functions = {
        name
        for name, obj in vars(jax).items()
        if not name.startswith("_")
        and (
            inspect.isfunction(obj)
            or (callable(obj) and name in scope.NON_TRANSFORMS)
            or name in ("custom_jvp", "custom_vjp")
        )
    }
    expected = {name for name in rows if "." not in name} | set(scope.NON_TRANSFORMS)
    exact("jax functions", functions, expected)
    for cls in ["custom_jvp", "custom_vjp"]:
        methods = {
            f"{cls}.{k}"
            for k, v in vars(getattr(jax, cls)).items()
            if not k.startswith("_") and callable(v)
        }
        exact(cls, methods, [name for name in rows if name.startswith(cls + ".")])
    for name in rows:
        obj = jax
        for part in name.split("."):
            obj = getattr(obj, part)
        require(callable(obj), name)
    return rows


def eager_cases():
    # Each case fixes both operation parameters and the active variable.
    for name in (
        "abs",
        "acos",
        "asin",
        "asinh",
        "atan",
        "atanh",
        "cosh",
        "expm1",
        "log1p",
        "rsqrt",
        "sinh",
        "square",
        "tan",
    ):
        yield name, f"Tensor.{name}", getattr(Tensor, name), getattr(LAX, name)
    yield "acosh", "acosh(x+1)", lambda x: (x + 1).acosh(), lambda x: LAX.acosh(x + 1)
    yield "integer_pow", "x**3", lambda x: x**3, lambda x: LAX.integer_pow(x, 3)
    yield "copy", "copy", Tensor.copy, jnp.copy
    yield (
        "clamp",
        "clamp",
        lambda x: x.clamp(0.25, 0.65),
        lambda x: LAX.clamp(jnp.array(0.25, x.dtype), x, jnp.array(0.65, x.dtype)),
    )
    yield "max", "maximum", lambda x: x.maximum(0.55), lambda x: jnp.maximum(x, 0.55)
    yield "min", "minimum", lambda x: x.minimum(0.55), lambda x: jnp.minimum(x, 0.55)
    for name in ("min", "max", "prod"):
        yield (
            "reduce_" + name,
            name,
            lambda x, n=name: getattr(x, n)(1),
            lambda x, n=name: getattr(LAX, "reduce_" + n)(x, (1,)),
        )
    for name in ("cumsum", "cumprod"):
        yield (
            name,
            name,
            lambda x, n=name: getattr(x, n)(1),
            lambda x, n=name: getattr(LAX, n)(x, 1),
        )
    yield (
        "cond",
        "cond",
        lambda x: ad.cond(x.sum(), lambda t: t * t, lambda t: -t, x),
        lambda x: LAX.cond(x.sum() > 0, lambda t: t * t, lambda t: -t, x),
    )
    yield (
        "concatenate",
        "cat",
        lambda x: Tensor.cat([x, -x], 0),
        lambda x: LAX.concatenate([x, -x], 0),
    )
    yield (
        "stack",
        "stack",
        lambda x: Tensor.stack([x, -x], 1),
        lambda x: LAX.stack([x, -x], 1),
    )
    yield (
        "unstack",
        "get_on_dim",
        lambda x: x.get_on_dim(0, 0),
        lambda x: LAX.unstack(x, 0)[0],
    )
    yield (
        "split",
        "split_with_sizes",
        lambda x: x.split_with_sizes([1, 1])[1],
        lambda x: LAX.split(x, (1, 1))[1],
    )
    yield (
        "squeeze",
        "unsqueeze / squeeze",
        lambda x: x.unsqueeze(0).squeeze(0),
        lambda x: LAX.squeeze(x[None, ...], (0,)),
    )
    yield "rev", "flip", lambda x: x.flip([1]), lambda x: LAX.rev(x, (1,))
    yield "tile", "repeat", lambda x: x.repeat((2, 1)), lambda x: LAX.tile(x, (2, 1))
    yield (
        "slice",
        "narrow",
        lambda x: x.narrow(1, 0, 1),
        lambda x: LAX.slice(x, (0, 0), (2, 1)),
    )
    yield (
        "pad",
        "pad_constant",
        lambda x: x.pad_constant([(1, 0), (0, 0)], 0.0),
        lambda x: LAX.pad(x, jnp.zeros((), x.dtype), ((1, 0, 0), (0, 0, 0))),
    )
    mask = Tensor([[1, 0], [0, 1]], dtype="uint8")
    yield (
        "select_n",
        "where_cond",
        lambda x: mask.where_cond(x, -x),
        lambda x: LAX.select(jnp.eye(2, dtype=bool), x, -x),
    )
    yield "sort", "sort", lambda x: x.sort(1), lambda x: LAX.sort(x, 1)
    yield "top_k", "topk", lambda x: x.topk(1), lambda x: LAX.top_k(x, 1)[0]


def rejections():
    for name in ("ceil", "floor", "sign", "round"):
        yield name, name, getattr(Tensor, name), getattr(LAX, name)
    yield (
        "rem",
        "fmod",
        lambda x: x.fmod(0.45),
        lambda x: LAX.rem(x, jnp.asarray(0.45, dtype=x.dtype)),
    )


def classification(primitives):
    rows = {}
    grouped(rows, PARTIAL, scope.PARTIAL_PRIMITIVES)
    grouped(rows, MISSING, scope.MISSING_PRIMITIVES)
    for mode, cases in [
        ("SSA", scope.SSA.items()),
        ("eager", eager_cases()),
        ("拒绝", rejections()),
    ]:
        for stem, method, *_ in cases:
            require(stem not in rows, f"duplicate {stem}")
            note = scope.LIMITS.get(stem)
            if mode == "拒绝":
                note = "仅主值。Rivet 拒绝带轨迹输入，JAX 在此点有 JVP"
            rows[stem] = (PARTIAL if note else EQUAL, method, note or "限表中取样域")
    exact("primitive inventory", primitives, rows)
    return rows


def equations(jaxpr):
    for eqn in jaxpr.eqns:
        yield eqn.primitive
        for sub in core.jaxprs_in_params(eqn.params):
            yield from equations(sub)


def assert_trace(reference, sample, primitive):
    trace = jax.make_jaxpr(reference)(sample)
    require(
        any(p is primitive for p in equations(trace)),
        f"reference did not trace {primitive} in {trace}",
    )


def rejects(action, kind, message):
    try:
        action()
    except kind as exc:
        require(message in str(exc), f"unexpected diagnostic {exc}")
    else:
        raise AssertionError(f"did not raise {kind.__name__}: {message}")


def check_primitive(primitives, dtype, stem, fn, ref, refusal=False):
    base = np.asarray([[0.36, 0.12], [0.73, 0.61]], dtype=dtype)
    # The initialized arrays are deliberately shared across the two frameworks.
    rng = np.random.default_rng(SEED)
    direction = rng.normal(size=base.shape).astype(dtype)
    x, d = map(Tensor.from_numpy, (base, direction))
    a, b = map(jnp.asarray, (base, direction))
    assert_trace(ref, a, primitives[stem][0])
    errors = {}

    def check(stage, actual, expected):
        actual = actual.numpy()
        expected = np.asarray(expected)
        tol = 5e-5 if dtype == "float32" else 2e-11
        np.testing.assert_allclose(
            actual,
            expected,
            rtol=tol,
            atol=tol,
            strict=True,
            err_msg=f"{stem} {dtype} {stage}",
        )
        errors[stage] = float(np.max(np.abs(actual - expected)))

    primal, tangent = jax.jvp(ref, (a,), (b,))
    check("value", fn(x), primal)
    if refusal:
        rejects(lambda: ad.jvp(fn, x, d), ad.AutogradError, "BackwardUnsupported")
        return errors
    check("jvp", ad.jvp(fn, x, d)[1], tangent)
    value, pull = ad.vjp(fn, x)
    cot = rng.normal(size=value.shape).astype(dtype)
    check("vjp", pull(Tensor.from_numpy(cot)), jax.vjp(ref, a)[1](jnp.asarray(cot))[0])
    other = np.stack((base, base[:, ::-1]))
    check(
        "batch",
        ad.vmap(fn)(Tensor.from_numpy(other)),
        jax.vmap(ref)(jnp.asarray(other)),
    )
    for order in range(1, 4):
        fn = directional(fn, d)
        ref = matrix.directional(ref, b)
        if order >= 2:
            check(f"d{order}", fn(x), ref(a))
    bad = Tensor(1.0, dtype=dtype)
    rejects(lambda: pull(bad), ad.AutogradError, "SeedMismatch")
    return errors


def directional(fn, d):
    return lambda x: ad.jvp(fn, x, d)[1]


def probe_primitives(primitives):
    results = {}
    for dtype in DTYPES:
        registry = ad.PrimitiveRegistry()
        selected = {key: (fn, ref) for key, fn, ref in matrix.cases(dtype)}
        for name, case in scope.SSA.items():
            fn, ref = selected[case]
            sample = jnp.asarray([[0.3, 0.45], [0.6, 0.75]], dtype=dtype)
            assert_trace(ref, sample, primitives[name][0])
            matrix.probe(registry, dtype, case, fn, ref)
        for refused, cases in ((False, eager_cases()), (True, rejections())):
            for name, _, fn, ref in cases:
                try:
                    results[f"{dtype}/{name}"] = check_primitive(
                        primitives, dtype, name, fn, ref, refused
                    )
                except Exception as e:
                    e.add_note(f"JAX primitive {name}, {dtype}")
                    raise
    return results


def wrap(lib, op, fn, inner):
    """Keep each adapter scalar-valued without detaching directions or seeds."""

    def slope(x):
        return sum(c * n * x ** (n - 1) for c, n in polynomial_terms(inner) if n)

    if op == "custom_jvp":
        rule = lib.custom_jvp(fn)

        def tangent(primals, directions):
            x = primals[0]
            return fn(x), slope(x) * directions[0]

        rule.defjvp(tangent)
        return rule
    if op in ("custom_vjp", "custom_gradient"):
        if op == "custom_gradient" and lib is jax:
            return jax.custom_gradient(lambda z: (fn(z), lambda g: (slope(z) * g,)))
        rule = lib.custom_vjp(fn)

        def pull(x, g):
            return (slope(x) * g,)

        rule.defvjp(
            lambda x: (fn(x), x),
            pull,
            **({"supports_higher_order": True} if lib is ad else {}),
        )
        return rule
    region = lib if lib is ad else jax.lax
    if op == "lax.cond":
        return lambda x: region.cond(x if lib is ad else x > 0, fn, lambda a: -a, x)
    if op == "lax.switch":
        return lambda x: region.switch(1, [lambda a: -a, fn], x)
    if op == "lax.fori_loop":
        return lambda x: region.fori_loop(0, 1, lambda i, y: fn(y), x)
    if op == "lax.scan":
        return lambda x: region.scan(lambda c, y: (fn(c), y), x, x.reshape((1,)))[0]
    if op in ("lax.map", "numpy.vectorize"):
        if lib is ad:
            return lambda x: ad.vmap(fn)(x.reshape((1,))).sum()
        if op == "lax.map":
            return lambda x: jax.lax.map(fn, x.reshape((1,))).sum()
        return lambda x: jnp.vectorize(fn)(x.reshape((1,))).sum()
    transform = getattr(lib, "checkpoint" if lib is ad and op == "remat" else op)
    if op == "value_and_grad":
        return lambda x: sum(transform(fn)(x))
    if op == "jvp":
        if lib is ad:
            return lambda x: transform(fn, x, 2 * x)[1]
        return lambda x: transform(fn, (x,), (2 * x,))[1]
    if op == "vjp":
        if lib is ad:
            return lambda x: transform(fn, x)[1](x * x)
        return lambda x: transform(fn, x)[1](x * x)[0]
    if op == "linearize":
        return lambda x: transform(fn, x)[1](-x)
    if op == "linear_transpose":

        def apply(x):
            _, push = lib.linearize(fn, x)
            return transform(push)(x)[0] if lib is ad else transform(push, x)(x)[0]

        return apply
    if op == "vmap":
        return lambda x: transform(fn)(x.reshape((1,))).sum()
    if op in ("checkpoint", "remat") and lib is ad:
        return lambda x: transform(fn, x)
    return transform(fn)


def scalar(lib, ops):
    def base(x):
        return x**7

    fn = base
    for i, op in enumerate(ops):
        fn = wrap(lib, op, fn, ops[:i])
    x = (
        Tensor(1.25, dtype="float64")
        if lib is ad
        else jnp.asarray(1.25, dtype="float64")
    )
    value = fn(x)
    require(
        value.shape == () and str(value.dtype) == "float64",
        f"invalid output {ops}: {value}",
    )
    return float(value.item())


def polynomial_terms(ops):
    terms = [(1, 7)]
    for op in ops:
        next_terms = []
        for c, n in terms:
            if op == "value_and_grad":
                next_terms.extend(((c, n), (c * n, n - 1)))
            elif op in ("grad", "jacfwd", "jacrev", "jacobian"):
                next_terms.append((c * n, n - 1))
            elif op == "hessian":
                next_terms.append((c * n * (n - 1), n - 2))
            elif op == "vjp":
                next_terms.append((c * n, n + 1))
            elif op in ("linearize", "jvp", "linear_transpose"):
                next_terms.append(
                    (c * n * {"linearize": -1, "jvp": 2, "linear_transpose": 1}[op], n)
                )
            elif op in scope.PAIRED:
                next_terms.append((c, n))
            else:
                raise ValueError(op)
        terms = next_terms
    return terms


def polynomial(ops):
    return sum(c * 1.25**n for c, n in polynomial_terms(ops))


TRIPLES = [
    ("grad", "grad", "grad"),
    ("jvp", "vjp", "jvp"),
    ("vjp", "jvp", "vjp"),
    ("linearize", "grad", "vjp"),
    ("grad", "vmap", "jit"),
    ("grad", "jit", "grad"),
    ("checkpoint", "grad", "grad"),
    ("jacfwd", "jacrev", "hessian"),
    ("linear_transpose", "jvp", "grad"),
    ("custom_jvp", "grad", "vmap"),
    ("custom_vjp", "grad", "grad"),
    ("lax.scan", "grad", "vmap"),
    ("lax.cond", "vmap", "grad"),
    ("grad", "custom_jvp", "grad"),
    ("lax.fori_loop", "checkpoint", "grad"),
]


def compositions():
    cells = {}
    for ops in itertools.chain(
        ((op,) for op in scope.PAIRED),
        itertools.product(scope.PAIRED, repeat=2),
        TRIPLES,
    ):
        expected = polynomial(ops)
        # Require a precise diagnostic for every known gap. Neither an
        # unexpected success nor a different failure can keep the cell green.
        reference_rejects = (
            len(ops) == 2
            and ops[0] in ("custom_vjp", "custom_gradient")
            and ops[1] in ("jacfwd", "jvp", "linearize")
        )
        rivet_rejects = ops == ("lax.cond", "jit")
        try:
            for lib, refusal in ((jax, reference_rejects), (ad, rivet_rejects)):
                if refusal:
                    if lib is jax:
                        rejects(
                            lambda ops=ops: scalar(jax, ops),
                            TypeError,
                            "forward-mode autodiff",
                        )
                    else:
                        rejects(
                            lambda ops=ops: scalar(ad, ops),
                            ValueError,
                            "backend does not support cond",
                        )
                else:
                    value = scalar(lib, ops)
                    np.testing.assert_allclose(
                        value, expected, rtol=2e-12, atol=1e-12, err_msg=str(ops)
                    )
        except Exception as exc:
            exc.add_note(f"inner to outer: {ops}")
            raise
        cells[ops] = "J" if reference_rejects else ("R" if rivet_rejects else "✓")
    return cells


def boundaries():
    """Assert the precise reference failure, instead of treating all errors alike."""
    x = jnp.asarray(2.0)
    t = Tensor(2.0)
    rejects(lambda: jax.grad(lambda z: z * z)(z=x), TypeError, "positional arguments")
    require(ad.grad(lambda z: z * z)(z=t).item() == 4.0, "keyword argnums")

    def square(z):
        return z * z

    def fwd(z):
        return square(z), z

    def bwd(z, seed):
        return (3 * z * seed,)

    custom = jax.custom_vjp(square)
    custom.defvjp(fwd, bwd)
    require(float(jax.grad(custom)(x)) == 6.0, "JAX VJP control")
    rejects(lambda: jax.jvp(custom, (x,), (x,)), TypeError, "forward-mode autodiff")
    local = ad.custom_vjp(square)
    local.defvjp(fwd, bwd)
    rejects(lambda: ad.jvp(local, t, t), ad.AutogradError, "HigherOrderUnsupported")
    local.defvjp(fwd, bwd, supports_higher_order=True)
    require(ad.jvp(local, t, t)[1].item() == 12.0, "transposed custom rule")
    require(ad.grad(local)(t).item() == 6.0, "Rivet VJP control")

    def while_example(z, n):
        return LAX.while_loop(lambda a: a < n, lambda a: 2 * a, z)

    def for_example(z, n):
        return LAX.fori_loop(0, n, lambda i, a: 2 * a + i, z)

    count = jnp.asarray(5)
    n = Tensor(5, dtype="int64")
    for reference, fn, expected in [
        (
            while_example,
            lambda z, n: ad.while_loop(
                lambda a: a.lt_scalar(n.item()), lambda a: 2 * a, z, max_steps=5
            ),
            4.0,
        ),
        (
            for_example,
            lambda z, n: ad.fori_loop(0, n, lambda i, a: 2 * a + i, z, max_steps=5),
            32.0,
        ),
    ]:
        ref_fwd = jax.jit(
            lambda z, n, g=reference: jax.jvp(lambda u: g(u, n), (z,), (z,))
        )
        ref_y, ref_dy = ref_fwd(x, count)
        rejects(
            lambda f=reference: jax.jit(jax.grad(f))(x, count),
            ValueError,
            "Reverse-mode differentiation",
        )
        y, dy = ad.jvp(lambda z, f=fn: f(z, n), t, t)
        require(
            y.item() == float(ref_y) and dy.item() == float(ref_dy), "dynamic loop JVP"
        )
        require(ad.grad(lambda z, f=fn: f(z, n))(t).item() == expected, "bounded VJP")
    rejects(lambda: jax.grad(square)(2), TypeError, "real- or complex-valued inputs")
    rejects(
        lambda: ad.grad(square)(Tensor(2, dtype="int64")),
        ad.AutogradError,
        "InvalidLeaf",
    )
    return [
        (
            "jax.grad(f)(z=x)",
            "超出",
            "仅按关键字提供第零实参。JAX TypeError，Rivet 梯度 4",
        ),
        (
            "jax.jvp(custom_vjp)",
            "参考不支持",
            "JAX TypeError，Rivet 默认同样拒绝，声明可转置后方向导数为 12",
        ),
        (
            "jax.jit(grad(lax.fori_loop))",
            "超出",
            "动态上界 5，JAX 反向 ValueError，Rivet 有界梯度 32",
        ),
        (
            "jax.jit(grad(lax.while_loop))",
            "超出",
            "动态谓词，JAX 反向 ValueError，Rivet 有界梯度 4",
        ),
        (
            "jax.grad(f)(int64)",
            "参考不支持",
            "默认设置下 JAX TypeError，Rivet InvalidLeaf",
        ),
    ]


def configure():
    exact("JAX/JAXLIB", {jax.__version__, jaxlib.__version__}, {scope.JAX_VERSION})
    jax.config.update("jax_enable_x64", True)
    jax.config.update("jax_platforms", "cpu")
    require(jax.default_backend() == "cpu", "expected CPU JAX")
    require(not jax.config.jax_disable_jit, "cannot check jit while disabled")
    require(__debug__, "matrix assertions must be enabled")


def signature(primitives, transforms):
    inventory = {
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "transforms": sorted(transforms),
        "primitives": {
            k: (p.name, sorted(exports)) for k, (p, exports) in primitives.items()
        },
    }
    return hashlib.sha256(json.dumps(inventory, sort_keys=True).encode()).hexdigest()


def digest(rows):
    counts = Counter(status for status, _, _ in rows.values())
    return "、".join(f"{label} {counts[label]}" for label in [EQUAL, PARTIAL, MISSING])


def render(primitives, rows, functions, cells, limits):
    tested = {k for k, _, _, _ in eager_cases()}
    refused = {k for k, _, _, _ in rejections()}
    n = len(scope.PAIRED)
    pairs = Counter(code for ops, code in cells.items() if len(ops) == 2)
    scope_hash = signature(primitives, functions)
    lines = [
        "# JAX 公开接口与 CPU 导数清单",
        "",
        (
            "由 [check_jax_inventory.py](../../bench/validation/check_jax_inventory.py) 重新执行生成。"
            "映射及边界逐项登记在 [jax_inventory_scope.py](../../bench/validation/jax_inventory_scope.py)。"
            "设备能力声明见[算子表](operator_matrix.md)，这里只给实测签名和已审阅的差距。"
        ),
        "",
        "## 冻结范围",
        "",
        f"- JAX 和 jaxlib 均为 {scope.JAX_VERSION}，CPU 开启 x64。清单 SHA-256 为 `{scope_hash}`。",
        (
            f"- 本地参考源码固定在 [jax@{scope.JAX_SOURCE[:10]}](https://github.com/jax-ml/jax/blob/{scope.JAX_SOURCE}/docs/jax.rst)。"
            "该版本的源码文档列出 custom_vjp.defremat 和 execution_options，安装包未导出这两项。"
            "运行时可调用的 custom_vjp.defvjp_with_logs 单独列出。更换版本时须审阅新增、移除、别名和语义变化，再更新版本、范围和报告。"
        ),
        (
            f"- 变换 {len(functions)} 项，{digest(functions)}。核对 jax 顶层函数和自定义 JVP/VJP 注册方法，"
            "并显式纳入下表的子模块入口。顶层配置、设备管理、数组构造、类型和诊断工具排除项见 NON_TRANSFORMS。"
            "本表不枚举任意第三方扩展和 JAX 的私有实现。"
        ),
        (
            f"- 公开原语对象 {len(primitives)} 个，{digest(rows)}。按导出对象身份去重，同一对象可有多个名字。"
            "以首个公开路径标识，另一列列出全部导出所在模块。检查以下模块的公开 Primitive 实例。"
        ),
        "",
        "、".join(f"`{module}`" for module in scope.MODULES),
        "",
        (
            "版本不匹配、未分类的新增条目、失效映射、数值偏差和异常类型变化均会使检查失败。"
            "通过 --check 还会检测导出路径、别名与组合结果变化。基准主机和误差记录见[独立快照](results/jax_inventory_cpu.json)。"
        ),
        "",
        "## 读表约定",
        "",
        (
            "等价只指列出的输入和变换通过。部分支持表明接口、定义域、精度或变换仍有限制。缺失指没有语义相同的公开入口。"
            "未验证表示只核对了接口或实现范围，不能推断数值一致。超出和参考不支持按实际拒绝的调用形式单独记录。"
            "命中一个同名方法、底层核或导数注册项都不能单独证明等价。"
        ),
        "",
        (
            f"**S** 使用 [SSA 测量](../../bench/validation/check_autograd_matrix.py) 的 {len(scope.SSA)} 组固定签名。"
            "每组在 F32/F64 下检查主值、JVP、VJP、vmap、直接映射、双转置、一至三阶方向导数和错误输入规格查询。"
            "结果按 dtype、形状和容差核对，具体容差见脚本。"
            "只认定参考 Jaxpr 确实包含对应原语对象的样例。分解到多个原语的复合操作不会自动给内部原语记分。"
        ),
        "",
        (
            f"**E** 为 {len(tested)} 组 eager 实测。用 2×2 矩阵 [[0.36,0.12],[0.73,0.61]] 和 NumPy 种子 {SEED}，"
            "在 F32/F64 下检查主值、JVP、随机非均匀种子 VJP、两样本 vmap、二三阶方向导数和错误种子。"
            "相对和绝对容差 F32 取 5e−5，F64 取 2e−11。"
            f"**R** 为 {len(refused)} 组同样输入的主值及预期 JVP 拒绝。E 和 R 均检查参考 Jaxpr 中的对象身份。"
        ),
        "",
        "## 公开变换",
        "",
        "专项指 [F64 变换对照](../../bench/validation/jax_transform_checks.py)，覆盖抽象追踪、正反向复用、自定义规则、结构还原、循环与隐式求解。边界见下一表。",
        "",
        "| JAX 入口 | 状态 | Rivet 对应 | 证据 | 边界 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for name, (status, target, note) in sorted(functions.items()):
        if name in scope.PAIRED:
            evidence = "组合"
        elif name in (
            "lax.fori_loop",
            "lax.while_loop",
            "custom_vjp",
            "custom_vjp.defvjp",
        ):
            evidence = "边界"
        elif name == "lax.cond":
            evidence = "E"
        elif name in jax_transform_checks.COVERED:
            evidence = "专项"
        else:
            evidence = "未验证"
        lines.append(f"| `jax.{name}` | {status} | {target} | {evidence} | {note} |")
    lines.extend(
        [
            "",
            "## 明确的参考边界",
            "",
            (
                "动态循环给 JAX JIT 传入运行时边界并验证正向和 JVP。Rivet 的额外反向能力使用显式步数预算。"
                "统计与以上接口分类独立，同一入口可有多个不同的调用条件。"
            ),
            "",
            "| 形式 | 状态 | 观测 |",
            "| --- | --- | --- |",
            *(f"| `{name}` | {status} | {note} |" for name, status, note in limits),
            "",
            "## 有序组合",
            "",
            (
                "标量 F64，x=1.25，f(x)=x⁷。对每个组合分别核对两端与独立多项式。"
                f"{n * n} 个有序二元组合中 {pairs['✓']} 个两端均通过，{pairs['J']} 个 JAX 拒绝（J），{pairs['R']} 个 Rivet 拒绝（R）。"
                "行先变换，列后变换，表中的编号与下行一致。"
                "另有[非方形组合测试](../../tests/autograd/compiler/test_autograd_jit_structured.py)，检查嵌套编译、结构化参数、辅助输出、捕获的常量和空树。"
            ),
            "",
            (
                "组合范围为可按本脚本适配成标量函数的 23 个入口，含 remat 别名。"
                "cond 使用运行时谓词，switch 固定选择第二条分支。循环、映射和向量化各执行一个元素。"
                "自定义规则按内层多项式导数构造，Rivet 显式开启 custom_vjp 的高阶支持。"
                "JAX 对 custom_vjp 和 custom_gradient 的前向变换有明确限制。Rivet 的原生 JIT 拒绝动态 cond。"
                "CI 同时核对拒绝类型和诊断。其余入口单独列出边界或专项，不能由此推断任意嵌套均支持。"
            ),
            "",
            "、".join(f"{i} {name}" for i, name in enumerate(scope.PAIRED, 1)),
            "",
            "| 内层 / 外层 | " + " | ".join(str(i) for i in range(1, n + 1)) + " |",
            "| --- |" + " ---: |" * n,
        ]
    )
    for i, inner in enumerate(scope.PAIRED, 1):
        lines.append(
            f"| {i} {inner} | "
            + " | ".join(cells[inner, outer] for outer in scope.PAIRED)
            + " |"
        )
    lines.extend(
        [
            "",
            "另核对以下三层组合，箭头由内向外。每个组合都要求数值通过。",
            "",
            *(f"- {' → '.join(ops)}，结果 {polynomial(ops):.12g}" for ops in TRIPLES),
            "",
            "## 公开原语",
            "",
            "导出名默认为首列名称。括号记录运行时原语名。模块后带显式后缀时为该模块下的别名。",
            "",
            "| 导出名（内部名） | 公开模块 | 状态 | Rivet 样例或候选 | 证据 | 范围或差距 |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
    )
    for stem, (obj, exports) in sorted(primitives.items()):
        status, target, note = rows[stem]
        evidence = (
            "S"
            if stem in scope.SSA
            else "E"
            if stem in tested
            else "R"
            if stem in refused
            else "未验证"
        )
        attr = stem + "_p"
        modules = ", ".join(f"`{e.removesuffix('.' + attr)}`" for e in exports)
        lines.append(
            f"| `{attr}` (`{obj.name}`) | {modules} | {status} | {target} | {evidence} | {note} |"
        )
    lines.extend(
        [
            "",
            "## 复验",
            "",
            "在同一个已安装 Rivet 和 JAX CPU 的 Python 环境中运行。更新快照还需安装 PyTorch，并指定扩展构建方式。",
            "",
            "```bash",
            "JAX_PLATFORMS=cpu .venv/bin/python bench/validation/check_jax_inventory.py --check",
            "JAX_PLATFORMS=cpu .venv/bin/python bench/validation/check_jax_inventory.py --record --profile release",
            "```",
        ]
    )
    return "\n".join(lines) + "\n"


def command(*args):
    return subprocess.check_output(args, cwd=ROOT, text=True).strip()


def cell_counts(cells):
    return {
        str(count): dict(Counter(c for ops, c in cells.items() if len(ops) == count))
        for count in (1, 2, 3)
    }


def record(digest_value, errors, cells, profile):
    import torch

    from rivet import _rivet, tensor_allocator

    machine = platform.processor()
    cpu = Path("/proc/cpuinfo")
    if cpu.exists():
        machine = next(
            (
                line.partition(":")[2].strip()
                for line in cpu.read_text().splitlines()
                if line.startswith("model name")
            ),
            machine,
        )
    worst = {}
    for dtype in DTYPES:
        stages = sorted(
            {
                stage
                for name, values in errors.items()
                if name.startswith(dtype + "/")
                for stage in values
            }
        )
        for stage in stages:
            error, case = max(
                (values[stage], name)
                for name, values in errors.items()
                if name.startswith(dtype + "/") and stage in values
            )
            worst[dtype + "/" + stage] = {"max_abs": error, "case": case}
    with Path(_rivet.__file__).open("rb") as extension:
        extension_hash = hashlib.file_digest(extension, "sha256").hexdigest()
    snapshot = {
        "scope_sha256": digest_value,
        "jax": jax.__version__,
        "jaxlib": jaxlib.__version__,
        "jax_source_review": scope.JAX_SOURCE,
        "jax_enable_x64": jax.config.x64_enabled,
        "torch": torch.__version__,
        "numpy": np.__version__,
        "python": platform.python_version(),
        "rust": command("rustc", "--version"),
        "maturin": command("maturin", "--version"),
        "platform": platform.system()
        + " "
        + platform.release()
        + " "
        + platform.machine(),
        "cpu": machine,
        "cpu_affinity": sorted(os.sched_getaffinity(0))
        if hasattr(os, "sched_getaffinity")
        else None,
        "rayon_num_threads": os.getenv("RAYON_NUM_THREADS"),
        "openblas_num_threads": os.getenv("OPENBLAS_NUM_THREADS"),
        "clang": command("clang", "--version").splitlines()[0],
        "jax_backend": jax.default_backend(),
        "tensor_allocator": tensor_allocator(),
        "build_profile": profile,
        "git_base": command("git", "rev-parse", "HEAD"),
        "git_dirty": bool(command("git", "status", "--porcelain")),
        "extension_sha256": extension_hash,
        "input_seed": SEED,
        "cases": cell_counts(cells),
        "eager_worst_errors": worst,
    }
    RUN.parent.mkdir(parents=True, exist_ok=True)
    RUN.write_text(
        json.dumps(snapshot, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--record", action="store_true")
    parser.add_argument("--profile", choices=("release", "dev"))
    args = parser.parse_args()
    if args.record != (args.profile is not None):
        parser.error("use --record and --profile together")
    configure()
    primitives = discover()
    rows = classification(primitives)
    functions = transforms()
    errors = probe_primitives(primitives)
    cells = compositions()
    limits = boundaries()
    jax_transform_checks.check()
    content = render(primitives, rows, functions, cells, limits)
    digest_value = signature(primitives, functions)
    if args.check:
        require(
            REPORT.read_text() == content,
            "review the inventory before regenerating docs/autograd/jax_inventory.md",
        )
        snapshot = json.loads(RUN.read_text())
        require(
            snapshot["scope_sha256"] == digest_value
            and snapshot["cases"] == cell_counts(cells),
            "run --record to refresh version metadata and composition counts",
        )
    else:
        if args.record:
            record(digest_value, errors, cells, args.profile)
        REPORT.write_text(content)
    print(
        f"JAX {jax.__version__}: {len(primitives)} primitives, {len(functions)} transforms. Ordered pairs: {Counter(c for ops, c in cells.items() if len(ops) == 2)}"
    )


if __name__ == "__main__":
    main()
