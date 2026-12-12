"""Differentiate validation error through five functional momentum updates."""

from rivet import Tensor
from rivet.autograd import grad, sgd_step, value_and_grad


def training_loss(w):
    return 0.5 * (w - 3.0).square()


def validation_loss(initial, learning_rate, momentum, weight_decay):
    w = initial
    velocity = None
    gradient = grad(training_loss)
    for _ in range(5):
        w, velocity = sgd_step(
            w,
            gradient(w),
            learning_rate,
            velocity=velocity,
            momentum=momentum,
            weight_decay=weight_decay,
        )
    return 0.5 * (w - 2.0).square()


if __name__ == "__main__":
    args = tuple(Tensor(x, dtype="float64") for x in (1.0, 0.1, 0.5, 0.2))
    loss, gradients = value_and_grad(validation_loss, (0, 1, 2, 3))(*args)
    print("validation loss", loss.item())
    names = ("initial", "learning_rate", "momentum", "weight_decay")
    for name, derivative in zip(names, gradients, strict=True):
        print(name, derivative.item())
