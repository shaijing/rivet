use crate::tensor::batch::rules::*;

macro_rules! single_axis {
    ($($id:ident),+) => {$(
        rule!($id,1,usize,|[x],d| bind(p::$id,[x],axis(x,d)?));
    )+}
}
single_axis!(
    Sum,
    Mean,
    Min,
    Max,
    Var,
    Std,
    VarMean,
    StdMean,
    Prod,
    Cumsum,
    Cumprod,
    Cummin,
    Cummax,
    ArgMin,
    ArgMax,
    SumKeepdim,
    MinKeepdim,
    MaxKeepdim,
    MeanKeepdim,
    ArgMinKeepdim,
    ArgMaxKeepdim,
    ProdKeepdim,
    StdKeepdim,
    VarKeepdim,
    Softmax,
    LogSoftmax
);

macro_rules! axis_keep {
    ($($id:ident),+) => {$(
        rule!($id,1,(usize,bool),|[x],(d,k)| bind(p::$id,[x],(axis(x,d)?,k)));
    )+}
}
axis_keep!(
    AnyDim,
    AllDim,
    MinWithIndices,
    MaxWithIndices,
    Median,
    MedianWithIndices,
    NanSum,
    NanMean,
    NanMin,
    NanMax
);

macro_rules! dims {
    ($($id:ident),+) => {$(
        rule!($id,1,(&[isize],bool),|[x],(ds,k)| bind(p::$id,[x],(axes(ds,x.rank()-1)?.as_slice(),k)));
    )+}
}
dims!(SumDims, MeanDims, ProdDims, MinDims, MaxDims, LogSumExpDims);

macro_rules! stats {
    ($($id:ident),+) => {$(
        rule!($id,1,(&[isize],bool,usize),|[x],(ds,k,c)| bind(p::$id,[x],(axes(ds,x.rank()-1)?.as_slice(),k,c)));
    )+}
}
stats!(StdDims, VarDims, StdMeanDims, VarMeanDims);

macro_rules! all_axes {
    ($($id:ident => $method:ident),+) => {$(
        rule!($id,1,(),|[x],()| x.$method(&sample_axes(x),false));
    )+}
}
all_axes!(SumAll=>sum_dims,MeanAll=>mean_dims,MinAll=>min_dims,MaxAll=>max_dims,ProdAll=>prod_dims);

fn flatten_sample(x: &Tensor) -> Result<Tensor> {
    x.reshape((x.dims()[0], sample_numel(x)?))
}

rule!(Any, 1, (), |[x], ()| flatten_sample(x)?.any_dim(1, false));
rule!(All, 1, (), |[x], ()| flatten_sample(x)?.all_dim(1, false));
rule!(Norm, 1, (), |[x], ()| flatten_sample(x)?
    .vector_norm(1, 2.0, false));
rule!(NormL1, 1, (), |[x], ()| x
    .abs()?
    .sum_dims(&sample_axes(x), false));
rule!(VarWithCorrection, 1, (usize, usize), |[x], (d, c)| x
    .var_with_correction(axis(x, d)?, c));
rule!(StdWithCorrection, 1, (usize, usize), |[x], (d, c)| x
    .std_with_correction(axis(x, d)?, c));
rule!(Quantile, 1, (f64, usize, bool), |[x], (q, d, k)| x
    .quantile(q, axis(x, d)?, k));
rule!(Percentile, 1, (f64, usize, bool), |[x], (q, d, k)| x
    .percentile(q, axis(x, d)?, k));
rule!(VectorNorm, 1, (usize, f64, bool), |[x], (d, p, k)| x
    .vector_norm(axis(x, d)?, p, k));
rule!(Normalize, 1, (usize, f64, f64), |[x], (d, p, e)| x
    .normalize(axis(x, d)?, p, e));
rule!(CosineSimilarity, 2, (usize, f64), |[x, y], (d, e)| {
    let (x, y) = broadcast_pair(x, y)?;
    x.cosine_similarity(&y, axis(&x, d)?, e)
});
rule!(MaskedSoftmax, 2, usize, |[x, m], d| {
    let (x, m) = broadcast_pair(x, m)?;
    x.masked_softmax(&m, axis(&x, d)?)
});

macro_rules! masked {
    ($($id:ident),+) => {$(
        rule!($id,2,(Option<&[isize]>,bool),|[x,m],(ds,k)| {
            let (x,m)=broadcast_pair(x,m)?;
            let dims=match ds {Some(ds)=>axes(ds,x.rank()-1)?,None=>sample_axes(&x)};
            bind(p::$id,[&x,&m],(Some(dims.as_slice()),k))
        });
    )+}
}
masked!(MaskedMean, MaskedSum);

macro_rules! logsum {
    ($($id:ident),+) => {$(
        rule!($id,1,&[usize],|[x],ds| {
            let dims=ds.iter().map(|&d| axis(x,d)).collect::<Result<Vec<_>>>()?;
            bind(p::$id,[x],dims.as_slice())
        });
    )+}
}
logsum!(LogSumExp, LogSumExpKeepdim);
