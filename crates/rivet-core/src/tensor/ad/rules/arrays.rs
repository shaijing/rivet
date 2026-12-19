use super::*;
use crate::{AdvancedIndex, Device, FftNorm, PadMode, TensorIndex};

macro_rules! linear {
    ($($id:ident: $params:ty;)+) => {$(
        rule!(Linear, $id(1, $params), |[x], [dx], a, z|
            dx.through(x, move |d| bind(p::$id, [d], a)));
    )+};
}
linear! {
    Diagonal: (isize, usize, usize);
    Diag: isize;
    Trace: (isize, usize, usize);
    MatrixCopy: (bool, f64);
    Roll: (i32, usize);
    RepeatDim: (usize, usize);
    RepeatInterleave: (usize, usize);
    Unfold: (usize, usize, usize);
    PadWithSame: (usize, usize, usize);
    Fft: (isize, Option<usize>, FftNorm);
    FftComplex: (isize, Option<usize>, FftNorm);
    Ifft: (isize, Option<usize>, FftNorm);
    Rfft: (isize, Option<usize>, FftNorm);
    Irfft: (isize, Option<usize>, FftNorm);
}
rule!(Linear, Tril(1, isize), |[x], [dx], a, z| dx.map(
    Op::Triangle {
        upper: false,
        offset: a
    }
));
rule!(Linear, Triu(1, isize), |[x], [dx], a, z| dx.map(
    Op::Triangle {
        upper: true,
        offset: a
    }
));
rule!(Linear, ToDevice(1, &Device), |[x], [dx], a, z| dx
    .map(Op::Transfer(x.device().clone(), a.clone())));
rule!(Linear, CopyTo(1, &Device), |[x], [dx], a, z| dx
    .map(Op::Transfer(x.device().clone(), a.clone())));
rule!(Linear, Slice(1, &[TensorIndex]), |[x], [dx], a, z| dx
    .map(Op::BasicSlice(x.shape().clone(), a.to_vec())));
rule!(
    Linear,
    RollDims(1, (&[i32], &[isize])),
    |[x], [dx], a, z| {
        let (shift, axes) = (a.0.to_vec(), a.1.to_vec());
        dx.through(x, move |d| d.roll_dims(&shift, &axes))
    }
);
rule!(
    Linear,
    Pad(1, (&[(usize, usize)], PadMode)),
    |[x], [dx], a, z| {
        let padding = a.0.to_vec();
        dx.through(x, move |d| d.pad(&padding, a.1))
    }
);
rule!(Linear, PadConstant<T:TensorElement>(1,(&[(usize,usize)],T)), |[x],[dx],a,z| {
    let padding=a.0.to_vec();
    dx.through(x,move |d|d.pad(&padding,PadMode::Zero))
});
local_rule!(IndexSelect(2, usize), |[x, i], [dx, _di], a, z| dx.map(
    Op::Index {
        shape: x.shape().clone(),
        indices: i.clone(),
        axis: a,
        gather: false
    }
));
local_rule!(Gather(2, usize), |[x, i], [dx, _di], a, z| dx.map(
    Op::Index {
        shape: x.shape().clone(),
        indices: i.clone(),
        axis: a,
        gather: true
    }
));
local_rule!(Embedding(2, ()), |[x, i], [dx, _di], a, z| dx.map(
    Op::Index {
        shape: x.shape().clone(),
        indices: i.clone(),
        axis: 0,
        gather: false
    }
));
macro_rules! indexed {
    ($($id:ident: $params:ty;)+) => {$(
        local_rule!($id(2,$params), |[x,i],[dx,_di],a,z| {
            let index=i.clone();
            dx.through(x,move |d|bind(p::$id,[d,&index],a))
        });
    )+};
}
indexed! {
    Take: usize;

    MaskSelect: ();
    RepeatInterleaveCounts: usize;
}
local_rule!(GatherNd(2, ()), |[x, i], [dx, _di], a, z| {
    let index = i.clone();
    let shape = x.shape().clone();
    dx.paired(x, move |d, transpose| {
        if transpose {
            Tensor::zeros(&shape, d.dtype(), d.device())?.scatter_nd(&index, d, true)
        } else {
            d.gather_nd(&index)
        }
    })
});
local_rule!(MaskFill<T:TensorElement>(2,T), |[x,m],[dx,_dm],a,z| {
    let mask=m.clone();
    dx.through(x,move |d|mask.where_cond(&d.zeros_like()?,d))
});
local_rule!(SliceFill<T:TensorElement>(1,(&[TensorIndex],T)), |[x],[dx],a,z| {
    let indices=a.0.to_vec();
    let zeros=x.slice(&indices)?.zeros_like()?;
    dx.through(x,move |d|d.slice_assign(&indices,&zeros))
});
macro_rules! scatter {
    ($($id:ident: $params:ty;)+) => {$(
        local_rule!($id(3,$params), |[x,i,y],[dx,_di,dy],a,z| {
            let (ix,iy)=(i.clone(),i.clone());
            let (zx,zy)=(x.zeros_like()?,y.zeros_like()?);
            dx.through(x,move |d|bind(p::$id,[d,&ix,&zy],a))?
              .add(dy.through(y,move |d|bind(p::$id,[&zx,&iy,d],a))?)
        });
    )+};
}
scatter! {
    Scatter: usize;
    ScatterAdd: usize;
    IndexAdd: usize;
    SelectAssign: usize;
    ScatterNd: bool;
}
local_rule!(SliceAssign(2, &[TensorIndex]), |[x, y], [dx, dy], a, z| {
    let (ix, iy) = (a.to_vec(), a.to_vec());
    let (zx, zy) = (x.zeros_like()?, y.zeros_like()?);
    dx.through(x, move |d| d.slice_assign(&ix, &zy))?
        .add(dy.through(y, move |d| zx.slice_assign(&iy, d))?)
});
local_rule!(SliceScatter(2, (usize, usize)), |[x, y], [dx, dy], a, z| {
    let (zx, zy) = (x.zeros_like()?, y.zeros_like()?);
    dx.through(x, move |d| d.slice_scatter(&zy, a.0, a.1))?
        .add(dy.through(y, move |d| zx.slice_scatter(d, a.0, a.1))?)
});
local_rule!(SliceScatter0(2, usize), |[x, y], [dx, dy], a, z| {
    let (zx, zy) = (x.zeros_like()?, y.zeros_like()?);
    dx.through(x, move |d| d.slice_scatter0(&zy, a))?
        .add(dy.through(y, move |d| zx.slice_scatter0(d, a))?)
});

impl JvpRule<p::AdvancedIndex, (&Tensor, &[AdvancedIndex<'_>]), ()> for Custom {
    fn apply(
        op: p::AdvancedIndex,
        (input, indices): (&Tensor, &[AdvancedIndex<'_>]),
        (): (),
        frame: TransformFrame,
    ) -> Result<Tensor> {
        let (x, dx) = input.split_ad(frame);
        let (z, dz) = Context::with_parent(|| -> Result<_> {
            let z = bind(op, (x, indices), ())?;
            let owned: Vec<std::result::Result<Tensor, TensorIndex>> = indices
                .iter()
                .map(|i| match i {
                    AdvancedIndex::Basic(v) => Err(*v),
                    AdvancedIndex::Tensor(t) => Ok((*t).clone()),
                })
                .collect();
            let dz = dx.through(x, move |d| {
                let idx: Vec<_> = owned
                    .iter()
                    .map(|i| match i {
                        Ok(t) => AdvancedIndex::Tensor(t),
                        Err(v) => AdvancedIndex::Basic(*v),
                    })
                    .collect();
                d.advanced_index(&idx)
            })?;
            Ok((z, dz))
        })?;
        z.lift_ad(frame, dz)
    }
}

// Slice the logical index grid with the same clamping as the forward pass.
// This gives one scatter for the pullback, including per-example origins.
macro_rules! window_rule {
    ($op:ident) => {
        local_rule!($op(2, &[usize]), |[x, i], [dx, _di], a, z| {
            let sizes = a.to_vec();
            let index = i.clone();
            let shape = x.shape().clone();
            dx.paired(x, move |d, transpose| {
                let slice = |t: &Tensor| bind(p::$op, [t, &index], sizes.as_slice());
                if !transpose {
                    return slice(d);
                }
                let n = shape.checked_elem_count()?;
                let end = i64::try_from(n).map_err(|_| crate::Error::RangeOverflow)?;
                let grid = Tensor::arange(0i64, end, d.device())?.reshape(&shape)?;
                let offsets = slice(&grid)?.flatten_all()?;
                Tensor::zeros(n, d.dtype(), d.device())?
                    .index_add(&offsets, &d.flatten_all()?, 0)?
                    .reshape(&shape)
            })
        });
    };
}
window_rule!(DynamicSlice);
window_rule!(BatchDynamicSlice);
