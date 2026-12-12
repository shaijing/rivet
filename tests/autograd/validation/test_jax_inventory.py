"""The reference scope must fail closed on version, export, or evidence drift."""

import json

import pytest


@pytest.fixture(scope="module")
def inventory():
    pytest.importorskip(
        "jax", reason="the JAX reference job installs the pinned CPU wheel"
    )
    from bench.validation import check_jax_inventory

    return check_jax_inventory


def test_scope_hash_pins_aliases_and_public_namespace(inventory):
    catalog = inventory.discover()
    functions = inventory.transforms()
    snapshot = json.loads(inventory.RUN.read_text())
    assert inventory.signature(catalog, functions) == snapshot["scope_sha256"]
    assert snapshot["jax"] == snapshot["jaxlib"] == inventory.scope.JAX_VERSION
    assert snapshot["jax_enable_x64"] and snapshot["jax_backend"] == "cpu"
    assert snapshot["input_seed"] == inventory.SEED
    assert len(catalog) == 189 and len(functions) == 51
    obj, paths = catalog["call"]
    assert "jax.extend.core.primitives.closed_call_p" in paths
    catalog["call"] = obj, paths[:1]
    assert inventory.signature(catalog, functions) != snapshot["scope_sha256"]


def test_unclassified_entries_and_duplicate_assignments_are_errors(inventory):
    public = inventory.discover()
    rows = inventory.classification(public)
    assert rows.keys() == public.keys()
    public["future_op"] = public["mul"]
    with pytest.raises(AssertionError, match="future_op"):
        inventory.classification(public)
    with pytest.raises(AssertionError, match="duplicate assessment"):
        inventory.grouped(rows, inventory.MISSING, [("mul", "unrelated")])


def test_names_do_not_prove_a_primitive_or_a_supported_derivative(inventory):
    public = inventory.discover()
    x = inventory.jnp.ones(2)

    # The reference contains only negation despite its name.
    def sin(x):
        return -x

    with pytest.raises(AssertionError, match="did not trace"):
        inventory.assert_trace(sin, x, public["sin"][0])
    rows = inventory.classification(public)
    for name, *_ in inventory.rejections():
        assert rows[name][0] == inventory.PARTIAL
        assert "拒绝" in rows[name][2]
    for name, (status, _, _) in rows.items():
        if status == inventory.EQUAL:
            assert name in inventory.scope.SSA or name in {
                case[0] for case in inventory.eager_cases()
            }


def test_pair_orientation_and_exception_propagation(inventory, monkeypatch):
    # Inner JVP multiplies the derivative by 2x, inner VJP by x².
    point = 1.25
    assert inventory.polynomial(("jvp", "vjp")) == 98 * point**8
    assert inventory.polynomial(("vjp", "jvp")) == 112 * point**8

    def fail(lib, ops):
        if lib is inventory.ad:
            raise TypeError("real transform failure")
        return inventory.polynomial(ops)

    monkeypatch.setattr(inventory, "scalar", fail)
    with pytest.raises(TypeError, match="real transform failure"):
        inventory.compositions()


def test_unexpected_jax_version_fails_before_runtime_configuration(
    inventory, monkeypatch
):
    monkeypatch.setattr(inventory.jaxlib, "__version__", "0.0.0")
    with pytest.raises(AssertionError, match="JAX/JAXLIB"):
        inventory.configure()


def test_ordered_grid_requires_exact_known_rejections(inventory, monkeypatch):
    scope = inventory.scope
    monkeypatch.setattr(scope, "PAIRED", ("lax.cond", "jit", "custom_vjp", "jvp"))
    monkeypatch.setattr(inventory, "TRIPLES", [])

    def simulate(lib, ops):
        if lib is inventory.ad and ops == ("lax.cond", "jit"):
            raise ValueError("backend does not support cond")
        if lib is inventory.jax and ops == ("custom_vjp", "jvp"):
            raise TypeError("forward-mode autodiff")
        return inventory.polynomial(ops)

    monkeypatch.setattr(inventory, "scalar", simulate)
    cells = inventory.compositions()
    assert inventory.cell_counts(cells) == {
        "1": {"✓": 4},
        "2": {"✓": 14, "R": 1, "J": 1},
        "3": {},
    }
    assert cells["lax.cond", "jit"] == "R"
    assert cells["custom_vjp", "jvp"] == "J"
    monkeypatch.setattr(inventory, "scalar", lambda lib, ops: inventory.polynomial(ops))
    with pytest.raises(AssertionError, match="did not raise ValueError"):
        inventory.compositions()
