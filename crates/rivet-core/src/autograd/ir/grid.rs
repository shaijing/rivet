//! Coordinate views need only reshape and broadcast. Stack components
//! using the same balanced, disjoint indexed placements as static scans.
use super::Expr;
use crate::{GridIndexing, Result};

impl Expr {
    /// Broadcast a nonempty list of vector coordinates into grid views.
    pub fn meshgrid(inputs: &[&Self], indexing: GridIndexing) -> Result<Vec<Self>> {
        indexing.views(
            inputs,
            |x| (&x.spec().shape, &x.spec().device),
            |x, axis, shape| {
                inputs[0].check_scan_peer(x)?;
                let mut lane = vec![1; shape.rank()];
                lane[axis] = shape.dims()[axis];
                x.reshape(lane)?.broadcast_as(shape)
            },
        )
    }

    /// Stack the coordinate views along a new trailing axis in input order.
    pub fn cartesian_grid(inputs: &[&Self], indexing: GridIndexing) -> Result<Self> {
        let views = Self::meshgrid(inputs, indexing)?;
        let shape = views[0].spec().shape.clone();
        if let [only] = views.as_slice() {
            // A stack of one still owns its result even when a reshape
            // alone could alias a strided coordinate.
            let first = crate::Tensor::from_slice(&[0i64], 1, &only.spec().device)?;
            return only.reshape([shape.dims()[0], 1])?.index_select(&first, 1);
        }
        crate::autograd::scan::stack(views, &shape, shape.rank())
    }
}
