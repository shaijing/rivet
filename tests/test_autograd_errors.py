import rivet
from rivet.autograd import AutogradError


def test_autograd_error_is_exported_from_public_namespace():
    assert "autograd" in rivet.__all__
    assert rivet.autograd.AutogradError is AutogradError
    assert issubclass(AutogradError, RuntimeError)
    assert AutogradError.__module__ == "rivet.autograd"
