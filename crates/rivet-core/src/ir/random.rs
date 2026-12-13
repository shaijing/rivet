//! Explicit random draws are zero-input primitives. Keep the stream prefix
//! separate from the sample shape even when the total extent is unchanged.
use super::{Expr, Primitive, TensorSpec};
use crate::{DType, Error, Generator, RandomKey, Result, Tensor, WithDType};
use std::sync::Arc;

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
struct Draw {
    key: RandomKey,
    spec: TensorSpec,
    normal: bool,
    batch_rank: usize,
}

/// A replayable draw with an immutable key. Only the leading axes inserted
/// by a `Different` map select substreams. A `Same` map shares the draw.
#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct RandomDraw(Arc<Draw>);

thread_local! {
 static LOOP_LANES:std::cell::RefCell<Vec<usize>>=const{std::cell::RefCell::new(vec![])};
}

pub(super) fn loop_lane(index: usize) -> impl Drop {
    LOOP_LANES.with_borrow_mut(|s| s.push(index));
    std::mem::DropGuard::new((), |_| {
        LOOP_LANES.with_borrow_mut(|s| {
            s.pop();
        })
    })
}
impl RandomDraw {
    /// Draw independent uniform samples in [0, 1).
    pub fn uniform(key: RandomKey, spec: TensorSpec) -> Self {
        Self(Arc::new(Draw {
            key,
            spec,
            normal: false,
            batch_rank: 0,
        }))
    }

    /// Draw standard normal samples.
    pub fn normal(key: RandomKey, spec: TensorSpec) -> Self {
        Self(Arc::new(Draw {
            key,
            spec,
            normal: true,
            batch_rank: 0,
        }))
    }

    pub fn kind(&self) -> crate::OpKind {
        if self.0.normal {
            crate::OpKind::RandomNormal
        } else {
            crate::OpKind::RandomUniform
        }
    }
    pub fn name(&self) -> &'static str {
        self.kind().name()
    }

    pub fn key(&self) -> RandomKey {
        self.0.key
    }

    pub fn spec(&self) -> &TensorSpec {
        &self.0.spec
    }

    /// Number of leading axes whose coordinates select child keys.
    pub fn batch_rank(&self) -> usize {
        self.0.batch_rank
    }

    pub(super) fn batched(&self, size: usize) -> Result<Self> {
        let spec = self.spec();
        let mut shape = spec.shape.dims().to_vec();
        shape.insert(0, size);
        Ok(Self(Arc::new(Draw {
            spec: TensorSpec::new(shape, spec.dtype, spec.device.clone())?,
            batch_rank: self.batch_rank() + 1,
            ..*self.0
        })))
    }

    // One output allocation, with no intermediate per-lane tensors.
    fn draw<T: WithDType>(
        &self,
        root: &Generator,
        sample: impl Fn(&mut Generator) -> T,
    ) -> Result<Tensor> {
        let spec = self.spec();
        let (batch, lane) = spec.shape.dims().split_at(self.batch_rank());
        Tensor::from_exact_writer(&spec.shape, &spec.device, |out| {
            if spec.shape.elem_count() == 0 {
                return Ok(());
            }
            // The whole nonempty shape was checked before allocation.
            let lane_len = lane.iter().product::<usize>();
            let mut coords = vec![0usize; batch.len()];
            for _ in 0..batch.iter().product::<usize>() {
                let mut stream = root.clone();
                for &i in &coords {
                    stream = stream.fork(i as u64);
                }
                for _ in 0..lane_len {
                    out.write_next(sample(&mut stream))?;
                }
                for (i, &extent) in coords.iter_mut().zip(batch).rev() {
                    *i += 1;
                    if *i < extent {
                        break;
                    }
                    *i = 0;
                }
            }
            Ok(())
        })
    }

    pub(super) fn materialize(&self) -> Result<Tensor> {
        let mut root = Generator::new(self.key().state());
        // An enclosing eager map or checkpoint selects the parent stream
        // once. All SSA batch coordinates are children of that stream.
        root.sample(self.name(), |g| {
            let mut stream =
                LOOP_LANES.with_borrow(|s| s.iter().fold(g.clone(), |g, &i| g.fork(i as u64)));
            let g = &mut stream;
            match (self.spec().dtype, self.0.normal) {
                (DType::F32, false) => self.draw(g, |s| s.sampled_uniform(24) as f32),
                (DType::F64, false) => self.draw(g, |s| s.sampled_uniform(53)),
                (DType::F32, true) => self.draw(g, |s| s.normal() as f32),
                (DType::F64, true) => self.draw(g, Generator::normal),
                (dtype, _) => Err(Error::UnsupportedDTypeForOp {
                    op: self.name(),
                    dtype,
                }),
            }
        })
    }
}

impl Expr {
    /// Trace a uniform draw using this expression's shape and dtype.
    /// Its value and tangent do not affect the draw.
    pub fn random_uniform(&self, key: RandomKey) -> Result<Self> {
        self.bind(
            Primitive::Random(RandomDraw::uniform(key, self.spec().clone())),
            &[],
        )
    }

    /// Trace a standard normal draw using this expression's shape and dtype.
    pub fn random_normal(&self, key: RandomKey) -> Result<Self> {
        self.bind(
            Primitive::Random(RandomDraw::normal(key, self.spec().clone())),
            &[],
        )
    }
}
