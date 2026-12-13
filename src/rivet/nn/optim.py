"""Optimizers and learning rate schedules backed by Rivet's Rust implementation.

Run `optimizer.step(model)` after backpropagation, then advance the scheduler
with `scheduler.step(optimizer)` at the chosen batch or epoch boundary. An
optimizer step replaces updated parameters with fresh leaves.
"""

from .._rivet import _nn

SGD = _nn._optim.SGD
Schedule = _nn._optim.Schedule
LrScheduler = _nn._optim.LrScheduler

__all__ = ["SGD", "LrScheduler", "Schedule"]
