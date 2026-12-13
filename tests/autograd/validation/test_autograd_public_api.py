"""Verify the installed autograd extension against its public Python interface."""

import ast
import inspect
import json
from pathlib import Path

import pytest

from rivet import Tensor, _rivet, autograd

ROOT = Path(__file__).resolve().parents[3]
STUB = ast.parse((ROOT / "src/rivet/autograd.pyi").read_text()).body
CLASSES = {node.name: node for node in STUB if isinstance(node, ast.ClassDef)}
# The shared stubs describe both wheels. These exports are gated by the
# nvidia-cuda feature in PyO3 and in rivet.autograd.
CUDA_CLASSES = {
    "CudaDonationBuffer",
    "CudaLinearMap",
    "CudaLinearizedProgram",
    "CudaMesh",
    "CudaMeshProgram",
    "CudaProgram",
}
CUDA_METHODS = {
    ("Program", "compile_cuda"),
    ("Program", "linearize_cuda"),
    ("FrozenProgram", "compile_cuda"),
}
CUDA_ENABLED = hasattr(_rivet, "CudaDevice")


def test_exported_autograd_names_match_stub_and_native_types():
    names = {
        node.name for node in STUB if isinstance(node, (ast.ClassDef, ast.FunctionDef))
    }
    for node in STUB:
        if isinstance(node, ast.Assign):
            alias = node.targets[0].id
            names.add(alias)
            assert getattr(autograd, alias) is getattr(autograd, node.value.id)
    if not CUDA_ENABLED:
        assert CUDA_CLASSES <= names
        names -= CUDA_CLASSES
    assert len(autograd.__all__) == len(set(autograd.__all__))
    assert set(autograd.__all__) == {n for n in names if not n.startswith("_")}
    for name, obj in vars(_rivet).items():
        if (
            not name.startswith("_")
            and getattr(obj, "__module__", None) == "rivet.autograd"
        ):
            assert name in autograd.__all__
            assert getattr(autograd, name) is obj


def check_signature(function, node, *, constructor=False):
    """Bind the shortest, longest and keyword calls permitted by each overload."""
    args = node.args
    signature = inspect.signature(function)
    pos = [*args.posonlyargs, *args.args]
    if constructor:
        pos = pos[1:]
    required = len(pos) - len(args.defaults)
    keywords = dict(
        zip((a.arg for a in args.kwonlyargs), args.kw_defaults, strict=True)
    )
    signature.bind(
        *[None] * required, **{k: None for k, d in keywords.items() if d is None}
    )
    signature.bind(*[None] * (len(pos) + bool(args.vararg)), **keywords)
    fixed = len(args.posonlyargs) or int(bool(pos) and pos[0].arg == "self")
    signature.bind(*[None] * fixed, **{p.arg: None for p in pos[fixed:]}, **keywords)
    # Reject public options added in native code without a stub entry.
    # Overloads can be narrower than the combined runtime signature.
    if not any(
        isinstance(d, ast.Name) and d.id == "overload" for d in node.decorator_list
    ):
        exposed = {
            p.name
            for p in signature.parameters.values()
            if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)
        }
        assert exposed <= {p.arg for p in pos} | keywords.keys(), (node.name, exposed)
    # PyO3 reports non-literal defaults (such as Vec::new()) as Ellipsis.
    defaults = [
        *zip(pos[required:], args.defaults, strict=True),
        *zip(args.kwonlyargs, args.kw_defaults, strict=True),
    ]
    for arg, default in defaults:
        if default is not None and isinstance(default, (ast.Constant, ast.Tuple)):
            actual = signature.parameters[arg.arg].default
            assert actual is ... or actual == ast.literal_eval(default), (
                node.name,
                arg.arg,
            )


def test_public_functions_and_class_members_accept_declared_calls():
    for node in STUB:
        if isinstance(node, ast.FunctionDef) and node.name in autograd.__all__:
            check_signature(getattr(autograd, node.name), node)
    for name, node in CLASSES.items():
        if name not in autograd.__all__:
            continue
        cls = getattr(autograd, name)
        assert inspect.isclass(cls)
        methods = [*node.body]
        for base in node.bases:
            if isinstance(base, ast.Name) and base.id in CLASSES:
                methods.extend(CLASSES[base.id].body)
        declared = set()
        for method in methods:
            if isinstance(method, ast.AnnAssign):
                declared.add(method.target.id)
            if not isinstance(method, ast.FunctionDef):
                continue
            if method.name == "__init__":
                check_signature(cls, method, constructor=True)
            if method.name.startswith("_"):
                continue
            if not CUDA_ENABLED and (name, method.name) in CUDA_METHODS:
                assert not hasattr(cls, method.name)
                continue
            declared.add(method.name)
            attr = getattr(cls, method.name)
            if any(
                isinstance(d, ast.Name) and d.id == "property"
                for d in method.decorator_list
            ):
                assert inspect.isdatadescriptor(attr), (name, method.name)
            else:
                check_signature(attr, method)
        assert {k for k in vars(cls) if not k.startswith("_")} <= declared, name


@pytest.mark.parametrize("method", ["item", "numpy"])
def test_dynamic_reads_never_return(method):
    with pytest.raises(TypeError, match="dynamic traced value"):
        autograd.make_ir(lambda x: getattr(x, method)(), Tensor(1.0))


def test_extension_contract():
    case = json.loads(
        (ROOT / "crates/rivet-core/tests/fixtures/autograd_extensions.json").read_text()
    )
    for name in (
        "gradients",
        "jet",
        "jet2",
        "gauss_newton_product",
        "gauss_newton_operator",
        "fisher_vector_product",
        "fisher_operator",
        "sparse_jacobian",
        "sparse_hessian",
        "ode_solve",
        "implicit_ridge",
    ):
        assert getattr(autograd, name) is getattr(_rivet, name)
    x = Tensor(case["x"], dtype="float64")
    d = Tensor(case["direction"], dtype="float64")
    leaf = x.require_grad()
    (dx,) = autograd.gradients(leaf.square(), leaf, create_graph=True)
    assert dx.detach().item() == case["gradient"]
    assert autograd.gradients(dx, leaf)[0].item() == case["hessian"]

    def square(t):
        return t.square()

    for key, transform in (("series", autograd.jet), ("coefficients", autograd.jet2)):
        _, terms = transform(square, (x,), ((d, x.zeros_like()),))
        assert [t.item() for t in terms] == case[key]
    assert autograd.gauss_newton_product(square, x, d).item() == case["metric_product"]
    assert autograd.fisher_vector_product(square, x, d).item() == case["metric_product"]
    assert autograd.sparse_jacobian(square, x).values.numpy().tolist() == [
        case["gradient"]
    ]
    assert autograd.sparse_hessian(square, x).values.numpy().tolist() == [
        case["hessian"]
    ]
    sol = autograd.ode_solve(lambda t, y, p: p, x, 0.0, 1.0, params=(x,))
    assert sol.value.item() == pytest.approx(case["ode"], abs=1e-12)
    ridge = autograd.implicit_ridge(x.reshape((1, 1)), d.reshape((1,)), x)
    assert ridge.numpy().tolist() == pytest.approx([case["ridge"]], abs=1e-12)
