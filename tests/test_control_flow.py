"""Structured control flow, nested output packing and staged callbacks."""

import numpy as np
import pytest

import rivet as rv


def integer(n, device="cpu"):
    return rv.Tensor(n, dtype="int64", device=device)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_dynamic_bounds_trace_once_and_execute_once(device):
    if device != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    traced = []

    @rv.jit
    def reduce(lo, hi, bias):
        def step(i, carry):
            traced.append(i.shape)
            return carry + i + bias

        return rv.fori_loop(lo, hi, step, bias)

    for lo, hi, bias in [(1, 4, 2), (0, 0, 0), (-3, 5, 4), (12, 5, 9)]:
        args = [integer(value, device) for value in (lo, hi, bias)]
        before = rv.XlaClient.thread_execute_count()
        result = reduce(*args)
        assert rv.XlaClient.thread_execute_count() - before == 1
        assert result.cpu().item() == bias + sum(i + bias for i in range(lo, hi))
    assert traced == [()]
    assert reduce.cache_info().misses == 1


def test_cond_traces_both_branches_and_preserves_nested_outputs():
    branches = []

    @rv.jit
    def choose(x, bias):
        def negative(t):
            branches.append("negative")
            return {"value": [t - bias], "original": (t,)}

        def positive(t):
            branches.append("positive")
            return {"original": (t,), "value": [t + bias]}

        return rv.cond(x < bias, negative, positive, x)

    for x in [1, 7]:
        out = choose(integer(x), integer(5))
        assert out["value"][0].item() == (x - 5 if x < 5 else x + 5)
        assert out["original"][0].item() == x
    assert sorted(branches) == ["negative", "positive"]


def test_while_and_cond_nested_with_captured_values():
    def run(start, limit, increment):
        def step(state):
            i = state["index"][0]
            current = state["sum"][0]
            updated = rv.cond(i < increment, lambda: current + i, lambda: current - i)
            return {"index": (i + increment,), "sum": [updated]}

        return rv.while_loop(
            lambda state: state["index"][0] < limit,
            step,
            {"sum": [start], "index": (start,)},
            max_steps=8,
        )

    args = [integer(x) for x in [0, 8, 2]]
    for f in [run, rv.jit(run)]:
        result = f(*args)
        assert result["sum"][0].item() == -12
        assert result["index"][0].item() == 8
    hlo = rv.make_ir(run, args).stablehlo_ir()
    assert "stablehlo.while" in hlo and "stablehlo.if" in hlo


@pytest.mark.parametrize("reverse", [False, True])
def test_scan_nested_inputs_outputs_and_reverse(reverse):
    def scan(x, y, init):
        def step(carry, item):
            value = carry[0] + item["xs"][0] * item["ys"]
            return (value,), {"total": [value], "old": carry}

        return rv.scan(step, (init,), {"xs": [x], "ys": y}, reverse=reverse)

    values = np.arange(1, 6, dtype=np.int64)
    products = values * (values + 1)
    new = (products[::-1].cumsum()[::-1] if reverse else products.cumsum()) + 1
    result = rv.jit(scan)(integer(values), integer(values + 1), integer(1))
    carry, history = result
    assert carry[0].item() == products.sum() + 1
    np.testing.assert_array_equal(history["total"][0].numpy(), new)
    np.testing.assert_array_equal(history["old"][0].numpy(), new - products)


def test_scan_no_input_and_zero_length_trace_once():
    for count in [0, 3]:
        traces = []

        def step(carry, item, traces=traces):
            assert item is None
            traces.append(carry.shape)
            return carry + carry, carry

        carry, history = rv.scan(step, integer(1), length=count)
        assert carry.item() == 2**count
        np.testing.assert_array_equal(history.numpy(), 2 ** np.arange(count))
        assert traces == [()]


def test_structured_flow_errors_and_python_exceptions():
    x = integer(1)
    with pytest.raises(ValueError, match="structure"):
        rv.cond(x < integer(0), lambda: [x], lambda: (x,))
    with pytest.raises(ValueError, match="structure"):
        rv.fori_loop(0, 3, lambda i, carry: (carry,), x)
    with pytest.raises(ValueError, match="structure"):
        rv.while_loop(lambda c: c < x, lambda c: [x], x)
    with pytest.raises(TypeError):
        rv.scan(lambda c, xs: c, x, length=2)

    def fail(i, carry):
        raise LookupError("body failure")

    with pytest.raises(LookupError, match="body failure"):
        rv.fori_loop(0, 2, fail, x)
    assert rv.TransformContext.depth() == 0


def test_vmap_while_divergent_lane_counts():
    limit = integer(5)
    one = integer(1)

    def advance(x):
        return rv.while_loop(lambda v: v < limit, lambda v: v + one, x, max_steps=5)

    arg = integer([0, 1, 3, 5, 8])
    expected = [5, 5, 5, 5, 8]
    for fn in [rv.vmap(advance), rv.jit(rv.vmap(advance))]:
        np.testing.assert_array_equal(fn(arg).numpy(), expected)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_static_loop_ad_and_remainder_unroll(checkpoint):
    def f(x):
        return rv.fori_loop(
            0, 3, lambda i, v: v * x, x, unroll=2, checkpoint=checkpoint
        )

    x = rv.Tensor(2.0, dtype="float32")
    dx = rv.Tensor(1.0, dtype="float32")
    assert f(x).item() == 16
    y, dy = rv.jvp(f, x, dx)
    assert (y.item(), dy.item()) == (16, 32)
    assert rv.grad(f, x).item() == 32
    _, series = rv.jet(f, x, [dx, None])
    assert [v.item() for v in series] == [32, 48]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_runtime_checks_only_for_executed_paths(device):
    if device != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    zero, one = integer(0, device), integer(1, device)

    @rv.jit
    def choose(x, divisor):
        return rv.cond(x > divisor, lambda: x, lambda: x / divisor)

    assert choose(one, zero).cpu().item() == 1
    with pytest.raises(RuntimeError, match="division by zero"):
        choose(zero, zero).block_until_ready()

    @rv.jit
    def run(x):
        return rv.while_loop(lambda i: i < one, lambda i: i, x, max_steps=1)

    assert run(one).cpu().item() == 1
    with pytest.raises(RuntimeError, match="max_steps"):
        run(zero).block_until_ready()


def test_bounded_while_scan_and_cond_differentiate_inside_maps():
    limit = rv.Tensor(3.0, dtype="float32")
    x = rv.Tensor([2.0, 3.0], dtype="float32")

    def square_once(a):
        return rv.while_loop(lambda c: c < limit, lambda c: c.square(), a, max_steps=3)

    def choose(a):
        return rv.cond(a < limit, lambda v: v.square(), lambda v: v + v, a)

    def product(a):
        return rv.scan(lambda c, v: (c * v, c * v), a, x)[0]

    def mapped_grad(f):
        return rv.jit(rv.vmap(lambda c: rv.grad(f, c)))(x).numpy()

    np.testing.assert_array_equal(mapped_grad(square_once), [4, 1])
    np.testing.assert_array_equal(mapped_grad(product), [6, 6])
    np.testing.assert_array_equal(mapped_grad(choose), [4, 2])


def test_scan_nested_history_jvp_and_pullback():
    def f(a):
        def step(carry, _):
            new = carry * a
            return new, {"new": (new,), "old": [carry], "unused": None}

        return rv.scan(step, a, length=2)

    x = rv.Tensor(2.0, dtype="float32")
    dx = rv.Tensor(1.0, dtype="float32")
    primal, tangent = rv.jvp(f, x, dx)
    assert primal[0].item() == 8
    assert tangent[0].item() == 12
    np.testing.assert_array_equal(tangent[1]["new"][0].numpy(), [4, 12])
    np.testing.assert_array_equal(tangent[1]["old"][0].numpy(), [1, 4])
    assert tangent[1]["unused"] is None
    _, pullback = rv.vjp(f, x)
    assert pullback(tangent).item() == 12**2 + 4**2 + 12**2 + 1**2 + 4**2


@pytest.mark.parametrize("checkpoint", [False, True])
def test_control_ad_portable_cpu_cuda(checkpoint):
    def run(x, limit, tangent):
        def f(t):
            start = rv.while_loop(
                lambda c: c < limit,
                lambda c: c.square(),
                t,
                max_steps=3,
                checkpoint=checkpoint,
            )

            def step(carry, _):
                y = rv.cond(
                    carry > limit, lambda: carry + carry, lambda: carry.square()
                )
                return y, None

            return rv.scan(step, start, length=2, checkpoint=checkpoint)[0]

        y, dy = rv.jvp(f, x, tangent)
        _, series = rv.jet(f, x, [tangent, None])
        return y, dy, rv.grad(f, x), *series

    def args(x, device):
        return [rv.Tensor(a, dtype="float32", device=device) for a in [x, 3.0, 1.0]]

    hlo = rv.make_ir(run, args(2.0, "cpu")).stablehlo_ir()
    assert "custom_call" not in hlo
    assert "stablehlo.while" in hlo and "stablehlo.if" in hlo
    clients = {"cpu": rv.XlaClient.cpu()}
    if rv.XlaClient.cuda_device_count():
        clients["cuda:0"] = rv.XlaClient.cuda()
    for device, client in clients.items():
        portable = client.compile_stablehlo(hlo)
        jit = rv.jit(run)
        for x, expected in [(2.0, [16, 16, 16, 16, 8]), (3.0, [18, 12, 12, 12, 4])]:
            for call, placement in [(jit, device), (portable, "cpu")]:
                result = call(*args(x, placement))
                assert [v.cpu().item() for v in result] == expected
        assert jit.cache_info().misses == 1


def test_unbounded_while_forward_and_reverse_contract():
    def double(x):
        return rv.while_loop(lambda y: y < 9.0, lambda y: y + y, x)

    x = rv.Tensor(2.0, dtype="float32")
    dx = rv.Tensor(1.0, dtype="float32")
    value, tangent = rv.jvp(double, x, dx)
    assert (value.item(), tangent.item()) == (16.0, 8.0)
    assert rv.grad(double, x).item() == 8.0


def test_mapped_cond_inactive_division_and_nested_capture():
    def choose(n):
        return rv.cond(n == 0, lambda: n, lambda: integer(6) / n)

    mapped = rv.jit(rv.vmap(choose))
    np.testing.assert_array_equal(mapped(integer([0, 2, 3])).numpy(), [0, 3, 2])


@pytest.mark.parametrize("checkpoint", [False, True])
def test_bounded_while_reverse_over_reverse(checkpoint):
    def f(x):
        return rv.while_loop(
            lambda y: y < 3.0,
            lambda y: y * y,
            x,
            max_steps=2,
            checkpoint=checkpoint,
        )

    second = rv.jit(lambda x: rv.grad(lambda y: rv.grad(f, y), x))
    assert second(rv.Tensor(2.0, dtype="float32")).item() == 2.0
    assert second(rv.Tensor(1.5, dtype="float32")).item() == 27.0


def test_nested_regions_freeze_and_replay_with_new_captures():
    def run(x, upper, threshold, step):
        def body(y):
            return rv.cond(y < threshold, lambda: y + step, lambda: y + y)

        return rv.while_loop(lambda y: y < upper, body, x, max_steps=6, checkpoint=True)

    ir = rv.make_ir(run, [integer(0)] * 4)
    ir.verify()
    assert "rivet.cond" in ir.pliron_ir()
    predicate, body = ir.regions
    assert isinstance(body, rv.NestedRegion)
    assert body.instruction == predicate.instruction
    assert body.primitive == "while_loop"
    assert body.max_steps == 6 and body.checkpoint
    assert isinstance(predicate.signature, rv.RegionSignature)
    assert predicate.signature.inputs == predicate.program.inputs
    assert isinstance(predicate.captures[0], rv.RegionCapture)
    assert [(v.input, v.parent_slot) for v in predicate.captures] == [(1, 1)]
    frozen = ir.freeze()
    del ir
    yes, no = frozen.regions[1].program.regions
    assert yes.role == "true_branch" and no.role == "false_branch"
    assert yes.program(integer(2), integer(5))[0].item() == 7
    assert no.program(integer(2))[0].item() == 4
    assert frozen(*map(integer, [0, 5, 3, 1])).item() == 6
    assert frozen(*map(integer, [0, 7, 3, 2])).item() == 8


def test_fori_selects_scan_or_while_regions():
    def add(i, x):
        return x + i

    fixed = rv.trace_jit(lambda x: rv.fori_loop(0, 5, add, x), integer(0))
    dynamic = rv.trace_jit(
        lambda x, n: rv.fori_loop(0, n, add, x), [integer(0), integer(5)]
    )
    for plan, name in [(fixed, "scan"), (dynamic, "while_loop")]:
        assert [r.role for r in plan.regions] == ["condition", "body"]
        assert all(r.primitive == name for r in plan.regions)
    assert fixed.regions[1].length == 5
    assert dynamic.regions[1].length is None
    assert fixed(integer(2)).item() == dynamic(integer(2), integer(5)).item() == 12


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_nested_runtime_check_in_loop_body_and_final_condition(device):
    if device != "cpu" and not rv.XlaClient.cuda_device_count():
        pytest.skip("requires PJRT CUDA")
    zero, one = integer(0, device), integer(1, device)

    @rv.jit
    def run(x, denominator):
        def step(i):
            return rv.cond(i == zero, lambda: one / denominator, lambda: i + one)

        return rv.while_loop(lambda i: i < one, step, x, max_steps=2)

    assert run(one, zero).cpu().item() == 1
    with pytest.raises(RuntimeError, match="division by zero"):
        run(zero, zero).block_until_ready()

    @rv.jit
    def check_final(x):
        return rv.while_loop(
            lambda i: one / i > zero, lambda i: i - one, x, max_steps=1
        )

    with pytest.raises(RuntimeError, match="division by zero"):
        check_final(one).block_until_ready()


@pytest.mark.parametrize("op", ["while", "fori", "scan"])
def test_loop_carry_signature_checked_even_without_iterations(op):
    initial = integer(1)

    def run(replacement):
        if op == "while":
            return rv.while_loop(lambda x: x < initial, lambda x: replacement, initial)
        if op == "fori":
            return rv.fori_loop(0, 0, lambda i, x: replacement, initial)
        return rv.scan(lambda x, item: (replacement, x), initial, length=0)

    for value in [integer([1]), rv.Tensor(1.0, dtype="float32")]:
        with pytest.raises(RuntimeError, match="carry leaf 0"):
            run(value)
    if rv.XlaClient.cuda_device_count():
        with pytest.raises(RuntimeError, match="device"):
            run(integer(1, "cuda:0"))


@pytest.mark.parametrize("op", ["cond", "while", "scan", "fori"])
def test_nested_mapped_derivatives_and_portable_execution(op):
    def scalar(x):
        if op == "cond":
            return rv.cond(x < 3.0, lambda: x * x, lambda: x + x)
        if op == "while":
            return rv.while_loop(lambda y: y < 3.0, lambda y: y * y, x, max_steps=3)
        if op == "scan":
            return rv.scan(lambda y, _: (y * x, None), x, length=2)[0]
        return rv.fori_loop(0, 2, lambda i, y: y * x, x, unroll=2)

    inner = rv.jit(scalar)
    mapped = rv.vmap(inner)

    def run(x, direction):
        y, dy = rv.jvp(mapped, x, direction)
        _, pull = rv.vjp(mapped, x)
        _, series = rv.jet(mapped, x, [direction, None])
        return (
            y,
            dy,
            pull(direction),
            series[1],
            rv.vmap(lambda t: rv.grad(inner, t))(x),
        )

    if op == "cond":
        value, first, second = [2.25, 4, 8], [3, 4, 2], [2, 2, 0]
    elif op == "while":
        value, first, second = [5.0625, 4, 4], [13.5, 4, 1], [27, 2, 0]
    else:
        value, first, second = [3.375, 8, 64], [6.75, 12, 48], [9, 12, 24]

    def args(device):
        return [
            rv.Tensor(items, dtype="float32", device=device)
            for items in ([1.5, 2, 4], [1, 1, 1])
        ]

    hlo = rv.make_ir(run, args("cpu")).stablehlo_ir(target="portable")
    assert "custom_call" not in hlo
    if op == "fori":
        assert "stablehlo.while" not in hlo
    clients = {"cpu": rv.XlaClient.cpu()}
    if rv.XlaClient.cuda_device_count():
        clients["cuda:0"] = rv.XlaClient.cuda()
    for device, client in clients.items():
        for call, placement in [
            (rv.jit(run), device),
            (client.compile_stablehlo(hlo), "cpu"),
        ]:
            outputs = call(*args(placement))
            expected = [value, first, first, second, first]
            for actual, reference in zip(outputs, expected, strict=True):
                np.testing.assert_array_equal(actual.cpu().numpy(), reference)


def test_vmap_shared_cond_keeps_checked_branch_lazy():
    def run(p, xs):
        return rv.vmap(lambda x: rv.cond(p, lambda: x + x, lambda: integer(6) / x))(xs)

    x = integer([0, 2, 3])
    pred = integer(0) < integer(1)
    hlo = rv.make_ir(run, [pred, x]).stablehlo_ir()
    assert "stablehlo.if" in hlo and "stablehlo.while" not in hlo
    compiled = rv.jit(run)
    np.testing.assert_array_equal(compiled(pred, x).numpy(), [0, 4, 6])
    with pytest.raises(RuntimeError, match="division by zero"):
        compiled(integer(0) > integer(1), x).block_until_ready()


def test_inactive_nan_gradients_agree_across_transform_order():
    def branch(t):
        return rv.cond(t > 0.0, lambda: t.sqrt(), lambda: (-t).sqrt())

    def loop(t):
        return rv.while_loop(lambda y: y > 0.0, lambda y: -y.sqrt(), t, max_steps=1)

    def run(x):
        def both(f):
            return rv.grad(lambda v: rv.vmap(f)(v).sum(), x), rv.vmap(
                lambda v: rv.grad(f, v)
            )(x)

        return *both(branch), *both(loop)

    def inputs(device):
        return rv.Tensor([-1.0, 1.0], dtype="float32", device=device)

    hlo = rv.make_ir(run, inputs("cpu")).stablehlo_ir(target="portable")
    clients = {"cpu": rv.XlaClient.cpu()}
    if rv.XlaClient.cuda_device_count():
        clients["cuda:0"] = rv.XlaClient.cuda()
    for device, client in clients.items():
        for results in (
            rv.jit(run)(inputs(device)),
            client.compile_stablehlo(hlo)(inputs("cpu")),
        ):
            for v, expected in zip(
                results, [[-0.5, 0.5]] * 2 + [[1.0, -0.5]] * 2, strict=True
            ):
                np.testing.assert_array_equal(v.cpu().numpy(), expected)


@pytest.mark.parametrize("checkpoint", [False, True])
def test_scan_reverse_unroll_and_capture_pullback(checkpoint):
    def run(x, scale):
        def step(carry, v):
            new = carry * scale + v
            return new, new

        return rv.scan(step, scale, x, reverse=True, unroll=2, checkpoint=checkpoint)

    x = rv.Tensor([1.0, 2.0, 3.0, 4.0, 5.0], dtype="float32")
    scale = rv.Tensor(2.0, dtype="float32")
    one = rv.Tensor(1.0, dtype="float32")

    def check(x, scale):
        (last, history), pull = rv.vjp(run, (x, scale))
        dx, ds = pull((one, x.ones_like()))
        return last, history, dx, ds

    last, history, dx, ds = rv.jit(check)(x, scale)
    # Reference recurrence with both the initial state and multiplier active.
    value, derivative = 2, 1
    values, derivatives = [], []
    for i in range(5, 0, -1):
        derivative = value + 2 * derivative
        value = value * 2 + i
        values.append(value)
        derivatives.append(derivative)
    assert last.item() == value
    np.testing.assert_array_equal(history.numpy(), values[::-1])
    np.testing.assert_array_equal(dx.numpy(), [2, 5, 11, 23, 47])
    assert ds.item() == derivative + sum(derivatives)


@pytest.mark.parametrize("op", ["while", "fori"])
def test_dynamic_reverse_reuses_one_program_across_trip_counts(op):
    def run(x, steps):
        def f(t):
            if op == "fori":
                return rv.fori_loop(0, steps, lambda i, y: y * t, t)
            zero = steps - steps
            _, result = rv.while_loop(
                lambda s: s[0] < steps,
                lambda s: (s[0] + 1, s[1] * t),
                (zero, t),
            )
            return result

        return rv.grad(f, x)

    def args(n, device):
        return rv.Tensor(1.01, dtype="float32", device=device), integer(n, device)

    hlo = rv.make_ir(run, args(0, "cpu")).stablehlo_ir(target="portable")
    assert "stablehlo.while" in hlo and "custom_call" not in hlo
    clients = {"cpu": rv.XlaClient.cpu()}
    if rv.XlaClient.cuda_device_count():
        clients["cuda:0"] = rv.XlaClient.cuda()
    for device, client in clients.items():
        compiled = rv.jit(run)
        portable = client.compile_stablehlo(hlo)
        for n in [0, 1, 3, 8, 15, 16, 17, 65]:
            expected = (n + 1) * 1.01**n
            for call, placement in [(compiled, device), (portable, "cpu")]:
                assert call(*args(n, placement)).cpu().item() == pytest.approx(
                    expected, rel=1e-5
                )
        assert compiled.cache_info().misses == 1


def test_dynamic_while_mapped_higher_derivatives_and_explicit_limit():
    def f(x, limit=None):
        return rv.while_loop(lambda y: y < 3.0, lambda y: y * y, x, max_steps=limit)

    x = rv.Tensor([1.5, 2.0, 4.0], dtype="float32")
    first = rv.jit(rv.vmap(lambda v: rv.grad(f, v)))
    second = rv.jit(rv.vmap(lambda v: rv.grad(lambda y: rv.grad(f, y), v)))
    np.testing.assert_array_equal(first(x).numpy(), [13.5, 4.0, 1.0])
    np.testing.assert_array_equal(second(x).numpy(), [27.0, 2.0, 0.0])
    with pytest.raises(RuntimeError, match="max_steps"):
        rv.jit(lambda v: rv.grad(lambda y: f(y, 1), v))(
            rv.Tensor(1.5, dtype="float32")
        ).block_until_ready()


@pytest.mark.parametrize("checkpoint", [False, True])
def test_nested_checkpoint_transitive_dependencies(checkpoint):
    # The nonlinear term reads a value updated through the other two leaves.
    def run(x):
        def step(i, state):
            a, b, c = state
            y = rv.cond(i < 4, lambda: a * a, lambda: a + c)
            return b, c, y

        return rv.fori_loop(0, 7, step, (x, x + 1.0, x + 2.0), checkpoint=checkpoint)[2]

    x = rv.Tensor(1.5, dtype="float32")
    dx = rv.Tensor(1.0, dtype="float32")
    expected = rv.jvp(run, x, dx)[1]
    assert rv.jit(lambda t: rv.grad(run, t))(x).item() == expected.item()
