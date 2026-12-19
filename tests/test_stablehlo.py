import numpy as np
import pytest

import rivet as rv


def test_stablehlo_export():
    x = rv.Tensor.ones((2, 3))
    bias = rv.Tensor.from_numpy(np.array([1.5, 2.5, -0.5], dtype=np.float32))
    program = rv.make_ir(lambda t: ((t + bias).sin().square(), bias, t), x)
    module = program.stablehlo_ir()
    assert module == program.freeze().stablehlo_ir()
    assert module.count("stablehlo.constant") == 1
    assert "stablehlo.sine" in module
    assert "stablehlo.multiply" in module
    assert "rivet." not in module
    ints = x.astype("int32")
    module = rv.make_ir(lambda t: t.floor_divide(t), ints).stablehlo_ir()
    assert "stablehlo.divide" in module and "custom_call" not in module
    for count in (-1, 32):
        with pytest.raises(RuntimeError, match="shift count"):
            rv.make_ir(lambda t, n=count: t.bitwise_left_shift(n), ints).stablehlo_ir()


def test_stablehlo_xla_cpu():
    jax = pytest.importorskip("jax", minversion="0.12.1")
    from jaxlib.mlir import ir
    from jaxlib.mlir._mlir_libs import _jax_mlir_ext
    from jaxlib.mlir.dialects import stablehlo

    device = jax.devices("cpu")[0]
    registry = ir.DialectRegistry()
    _jax_mlir_ext.register_dialects(registry)

    def compare(fn, *xs):
        text = rv.make_ir(fn, xs).stablehlo_ir()
        with ir.Context() as ctx:
            ctx.append_dialect_registry(registry)
            ctx.load_all_available_dialects()
            stablehlo.register_dialect(ctx)
            module = ir.Module.parse(text)
            assert module.operation.verify()
            assert stablehlo.serialize_portable_artifact(
                module, stablehlo.get_current_version()
            )
        executable = device.client.compile_and_load(text, [device])
        results = executable.execute([jax.device_put(x.numpy(), device) for x in xs])
        for actual, expected in zip(results, fn(*xs), strict=True):
            np.testing.assert_allclose(actual, expected.numpy(), rtol=2e-5, atol=2e-6)

    def values(*shape):
        a = np.linspace(-1, 1, np.prod(shape), dtype=np.float32)
        return rv.Tensor.from_numpy(a.reshape(shape))

    bias = values(4, 2).transpose(0, 1)

    def forward(x, w):
        y = (x @ w + bias).gelu()
        return y, y.sum(-1, keepdim=True), bias, y

    compare(
        lambda x: (
            x.erf(),
            x.gelu_erf(),
            x.softplus(),
            x.sinh(),
            x.cumsum(1),
            *x.cummax(1),
            x.argmax(1),
            *x.var_mean(1, correction=0),
        ),
        values(2, 5),
    )
    compare(forward, values(2, 3), values(3, 4))
    compare(lambda x, y: (x @ y,), values(2, 1, 3, 4), values(5, 4, 2))
    compare(
        lambda x: (x.transpose(0, 1).reshape((-1,)), x.mean(0), x * 2.5), values(2, 3)
    )
    compare(lambda x: (x.softmax(0), x.log_softmax(-1)), values(2, 3))
    compare(lambda x: (x * 2.5,), values(0, 3))
    for dtype in ("int16", "int32"):
        negative = rv.Tensor([-1, -32768], dtype=dtype)
        compare(lambda x, c=negative: (x + c,), rv.Tensor.ones((2,), dtype=dtype))

    def derivatives(t):
        def f(x):
            return x.sin().square() + x * 2.5

        v = rv.Tensor(1.0, dtype="float32")
        return rv.jvp(f, t, v)[1], rv.grad(f, t), rv.jet(f, t, [v, None])[1][1]

    compare(derivatives, rv.Tensor(0.4, dtype="float32"))


def test_triangular_lowering_targets():
    a = rv.Tensor.ones((3, 3))
    b = rv.Tensor.ones((3, 2))
    plan = rv.make_ir(lambda x, y: rv.linalg.triangular_solve(x, y, upper=True), [a, b])
    for p in (plan, plan.freeze()):
        assert "stablehlo.triangular_solve" in p.stablehlo_ir()
        assert "rivet_cuda_trsm_v1" in p.stablehlo_ir(target="cuda")
        cpu = p.stablehlo_ir(target="cpu")
        assert "stablehlo.custom_call" in cpu and "rivet_cpu_trsm_v1" in cpu
        with pytest.raises(ValueError, match="target"):
            p.stablehlo_ir(target="unknown")


def test_static_lowering_registry():
    for row in rv.Tensor.op_registry():
        op = rv.Primitive(row["name"])
        assert row["lowering_rule"] == op.lowering_rule
        assert (op.lowering_rule is not None) == (op.ir_kind == "direct")
        if op.ir_kind != "direct":
            assert op.lowering_strategy() is None

    assert rv.Primitive("add").lowering_strategy() == "stablehlo"
    assert rv.Primitive("layer_norm").lowering_strategy() == "decomposition"
    assert rv.Primitive("var").lowering_strategy(eager=True) == "decomposition"
    assert rv.Primitive("var").lowering_strategy() == "decomposition"
    div = rv.Primitive("div")
    assert div.lowering_strategy(dtype="float32") == "stablehlo"
    assert div.lowering_strategy(dtype="int64") == "stablehlo"
    assert div.lowering_strategy(dtype="int64", target="portable") == "stablehlo"
    with pytest.raises(ValueError, match="target"):
        div.lowering_strategy(target="unknown")
    with pytest.raises(ValueError, match="dtype"):
        div.lowering_strategy(dtype="unknown")


@pytest.mark.parametrize("target", ["cpu", "cuda", "portable"])
def test_lowering_strategy_matches_export(target):
    x = rv.Tensor([[4.0, 1.0], [1.0, 3.0]])
    solve = rv.Primitive("triangular_solve")
    strategy = solve.lowering_strategy(target=target)
    assert rv.Primitive("cholesky").lowering_strategy(target=target) == strategy
    plan = rv.make_ir(lambda a: rv.linalg.triangular_solve(a, a, upper=True), x)
    text = plan.stablehlo_ir(target=target)
    if target == "portable":
        assert strategy == "stablehlo"
        assert "stablehlo.triangular_solve" in text
    else:
        assert strategy == "vendor_ffi"
        assert f"rivet_{target}_trsm_v1" in text

    topk = rv.Primitive("topk")
    plan = rv.make_ir(lambda a: a.topk(1), x)
    if target == "cpu":
        assert topk.lowering_strategy(target=target) == "host_ffi"
        assert "rivet_host_topk_v1" in plan.stablehlo_ir(target=target)
    else:
        assert topk.lowering_strategy(target=target) is None
        with pytest.raises(RuntimeError, match="rivet.topk"):
            plan.stablehlo_ir(target=target)


def test_host_ffi_registry_and_dispatch_plan():
    handlers = rv.Tensor.host_ffi_registry()
    assert len(handlers) == len(set(handlers.values()))
    rows = rv.Tensor.op_registry()
    assert handlers == {
        row["name"]: row["host_ffi_target"]
        for row in rows
        if row["host_ffi_target"] is not None
    }
    assert "add" not in handlers
    assert "cholesky" not in handlers
    assert "float32" in rv.Tensor.op_info("div")["shared_dtypes"]
    assert "int64" in rv.Tensor.op_info("div")["shared_dtypes"]
    div = rv.Primitive("div")
    assert div.lowering_plan(dtype="float32") == {
        "strategy": "stablehlo",
        "ffi_target": None,
    }
    assert div.lowering_plan(dtype="int64") == {
        "strategy": "stablehlo",
        "ffi_target": None,
    }
    assert div.lowering_plan(dtype="int64", target="cuda") == div.lowering_plan(
        dtype="int64"
    )
    assert "var" not in handlers
    assert rv.Primitive("var").lowering_plan(eager=True)["ffi_target"] is None
    assert rv.Primitive("var").lowering_plan()["ffi_target"] is None
    for target in ["cpu", "cuda"]:
        assert rv.Primitive("cholesky").lowering_plan(target=target) == {
            "strategy": "vendor_ffi",
            "ffi_target": f"rivet_{target}_potrf_v1",
        }
    assert rv.Primitive("cholesky").lowering_plan(target="portable") == {
        "strategy": "stablehlo",
        "ffi_target": None,
    }
