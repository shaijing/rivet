//! Learning rate schedules. Step the scheduler after the optimizer update.

use std::f64::consts::FRAC_PI_2;

use rivet_core::Result;

use crate::invalid;

use super::{Sgd, sgd::validate_lr};

/// Learning rate access required by a scheduler.
pub trait LearningRate {
    fn lr(&self) -> f64;
    fn set_lr(&mut self, lr: f64) -> Result<()>;
}

impl LearningRate for Sgd {
    fn lr(&self) -> f64 {
        self.lr()
    }

    fn set_lr(&mut self, lr: f64) -> Result<()> {
        self.set_lr(lr)
    }
}

/// Learning rate policies for an optimizer with one learning rate.
#[derive(Clone, Debug)]
pub enum Schedule {
    Step {
        step_size: u64,
        gamma: f64,
    },
    /// Repeated milestones each apply one factor of gamma.
    MultiStep {
        milestones: Vec<u64>,
        gamma: f64,
    },
    Exponential {
        gamma: f64,
    },
    Linear {
        start_factor: f64,
        end_factor: f64,
        steps: u64,
    },
    /// Cosine annealing continues periodically after reaching the minimum.
    CosineAnnealing {
        steps: u64,
        min_lr: f64,
    },
}

impl Schedule {
    fn validate(&self) -> Result<()> {
        match self {
            Self::Step { step_size, gamma } => {
                positive_steps(*step_size)?;
                validate_lr(*gamma)
            }
            Self::MultiStep { milestones, gamma } => {
                if !milestones.is_sorted() {
                    return Err(invalid("scheduler", "milestones must be sorted"));
                }
                validate_lr(*gamma)
            }
            Self::Exponential { gamma } => validate_lr(*gamma),
            Self::Linear {
                start_factor,
                end_factor,
                steps,
            } => {
                positive_steps(*steps)?;
                if !(0.0..=1.0).contains(start_factor) || !(0.0..=1.0).contains(end_factor) {
                    return Err(invalid("scheduler", "linear factors must be in [0, 1]"));
                }
                Ok(())
            }
            Self::CosineAnnealing { steps, min_lr } => {
                positive_steps(*steps)?;
                validate_lr(*min_lr)
            }
        }
    }

    fn rate(&self, step: u64, base: f64, current: f64, absolute: bool) -> f64 {
        match self {
            Self::Step { step_size, gamma } => {
                if absolute {
                    base * gamma.powf((step / step_size) as f64)
                } else if step != 0 && step.is_multiple_of(*step_size) {
                    current * gamma
                } else {
                    current
                }
            }
            Self::MultiStep { milestones, gamma } => {
                let end = milestones.partition_point(|&at| at <= step);
                if absolute {
                    base * gamma.powf(end as f64)
                } else {
                    let start = milestones.partition_point(|&at| at < step);
                    current * gamma.powf((end - start) as f64)
                }
            }
            Self::Exponential { gamma } => {
                if absolute {
                    base * gamma.powf(step as f64)
                } else if step == 0 {
                    current
                } else {
                    current * gamma
                }
            }
            Self::Linear {
                start_factor,
                end_factor,
                steps,
            } => {
                let factor = |at| {
                    let progress = at as f64 / *steps as f64;
                    start_factor * (1.0 - progress) + end_factor * progress
                };
                if absolute {
                    base * factor(step.min(*steps))
                } else if step == 0 {
                    current * start_factor
                } else if step > *steps {
                    current
                } else {
                    let previous = factor(step - 1);
                    if previous == 0.0 {
                        base * factor(step)
                    } else {
                        current * (factor(step) / previous)
                    }
                }
            }
            Self::CosineAnnealing { steps, min_lr } => {
                let period = 2 * *steps as u128;
                let factor = |at| {
                    let distance = (at as u128 % period).abs_diff(*steps as u128);
                    (FRAC_PI_2 * distance as f64 / *steps as f64).sin().powi(2)
                };
                if absolute {
                    min_lr + (base - min_lr) * factor(step)
                } else if step == 0 {
                    current
                } else {
                    let previous = factor(step - 1);
                    if previous == 0.0 {
                        current + (base - min_lr) * factor(step)
                    } else {
                        min_lr + (current - min_lr) * (factor(step) / previous)
                    }
                }
            }
        }
    }
}

fn positive_steps(steps: u64) -> Result<()> {
    if steps == 0 {
        Err(invalid("scheduler", "step count must be positive"))
    } else {
        Ok(())
    }
}

/// Tracks progress for one schedule. Construction applies step zero.
#[derive(Clone, Debug)]
pub struct LrScheduler {
    schedule: Schedule,
    base_lr: f64,
    last_lr: f64,
    step_index: u64,
}

impl LrScheduler {
    pub fn new(optimizer: &mut (impl LearningRate + ?Sized), schedule: Schedule) -> Result<Self> {
        schedule.validate()?;
        let base_lr = optimizer.lr();
        validate_lr(base_lr)?;
        let mut scheduler = Self {
            schedule,
            base_lr,
            last_lr: base_lr,
            step_index: 0,
        };
        scheduler.update(optimizer, 0, false)?;
        Ok(scheduler)
    }

    pub fn step_index(&self) -> u64 {
        self.step_index
    }

    pub fn last_lr(&self) -> f64 {
        self.last_lr
    }

    pub fn step(&mut self, optimizer: &mut (impl LearningRate + ?Sized)) -> Result<f64> {
        let step = self
            .step_index
            .checked_add(1)
            .ok_or_else(|| invalid("scheduler", "step index overflow"))?;
        self.update(optimizer, step, false)
    }

    /// Seek using the schedule's closed form and the original base rate.
    pub fn set_step(
        &mut self,
        optimizer: &mut (impl LearningRate + ?Sized),
        step: u64,
    ) -> Result<f64> {
        self.update(optimizer, step, true)
    }

    /// Reapply the rate stored in this scheduler.
    pub fn apply(&self, optimizer: &mut (impl LearningRate + ?Sized)) -> Result<()> {
        optimizer.set_lr(self.last_lr)
    }

    fn update(
        &mut self,
        optimizer: &mut (impl LearningRate + ?Sized),
        step: u64,
        absolute: bool,
    ) -> Result<f64> {
        let current = optimizer.lr();
        validate_lr(current)?;
        let rate = self.schedule.rate(step, self.base_lr, current, absolute);
        validate_lr(rate)?;
        optimizer.set_lr(rate)?;
        self.step_index = step;
        self.last_lr = rate;
        Ok(rate)
    }
}
