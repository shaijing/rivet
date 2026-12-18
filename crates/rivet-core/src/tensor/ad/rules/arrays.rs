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
rule!(Custom, IndexSelect(2, usize), |[x, i], [dx, _di], a, z| dx
    .map(Op::Index {
        shape: x.shape().clone(),
        indices: i.clone(),
        axis: a,
        gather: false
    }));
rule!(Custom, Gather(2, usize), |[x, i], [dx, _di], a, z| dx.map(
    Op::Index {
        shape: x.shape().clone(),
        indices: i.clone(),
        axis: a,
        gather: true
    }
));
rule!(Custom, Embedding(2, ()), |[x, i], [dx, _di], a, z| dx.map(
    Op::Index {
        shape: x.shape().clone(),
        indices: i.clone(),
        axis: 0,
        gather: false
    }
));
macro_rules! indexed {
    ($($id:ident: $params:ty;)+) => {$(
        rule!(Custom, $id(2,$params), |[x,i],[dx,_di],a,z| {
            let index=i.clone();
            dx.through(x,move |d|bind(p::$id,[d,&index],a))
        });
    )+};
}
indexed! {
    Take: usize;
    GatherNd: ();
    MaskSelect: ();
    RepeatInterleaveCounts: usize;
}
rule!(Custom, MaskFill<T:TensorElement>(2,T), |[x,m],[dx,_dm],a,z| {
    let mask=m.clone();
    dx.through(x,move |d|mask.where_cond(&d.zeros_like()?,d))
});
rule!(Custom, SliceFill<T:TensorElement>(1,(&[TensorIndex],T)), |[x],[dx],a,z| {
    let indices=a.0.to_vec();
    let zeros=x.slice(&indices)?.zeros_like()?;
    dx.through(x,move |d|d.slice_assign(&indices,&zeros))
});
macro_rules! scatter {
    ($($id:ident: $params:ty;)+) => {$(
        rule!(Custom, $id(3,$params), |[x,i,y],[dx,_di,dy],a,z| {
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
rule!(
    Custom,
    SliceAssign(2, &[TensorIndex]),
    |[x, y], [dx, dy], a, z| {
        let (ix, iy) = (a.to_vec(), a.to_vec());
        let (zx, zy) = (x.zeros_like()?, y.zeros_like()?);
        dx.through(x, move |d| d.slice_assign(&ix, &zy))?
            .add(dy.through(y, move |d| zx.slice_assign(&iy, d))?)
    }
);
rule!(
    Custom,
    SliceScatter(2, (usize, usize)),
    |[x, y], [dx, dy], a, z| {
        let (zx, zy) = (x.zeros_like()?, y.zeros_like()?);
        dx.through(x, move |d| d.slice_scatter(&zy, a.0, a.1))?
            .add(dy.through(y, move |d| zx.slice_scatter(d, a.0, a.1))?)
    }
);
rule!(Custom, SliceScatter0(2, usize), |[x, y], [dx, dy], a, z| {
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
