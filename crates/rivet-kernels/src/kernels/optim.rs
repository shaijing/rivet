use cuda_host::cuda_module;

#[cuda_module]
mod optim_kernels {
    use super::super::{View, position};
    use cuda_device::{kernel, thread, uniform};

    macro_rules! update {
        ($t:ty, $out:expr, $next:expr, $param:expr, $grad:expr, $prev:expr,
         $p:expr, $g:expr, $m:expr, $len:expr, $lr:expr, $mu:expr, $scale:expr,
         $decay:expr, $nesterov:expr, $start:expr, $stride:expr) => {{
            let mut i = $start;
            let zero = 0.0 as $t;
            while i < $len {
                let weight = *$param.add(position(&$p, i));
                let mut gradient = *$grad.add(position(&$g, i));
                if $decay != 0.0 {
                    gradient += weight * ($decay as $t) + zero;
                }
                let direction = if $next.is_null() {
                    gradient
                } else {
                    let momentum = if $prev.is_null() {
                        gradient
                    } else {
                        let previous = *$prev.add(position(&$m, i));
                        (previous * ($mu as $t) + zero) + (gradient * ($scale as $t) + zero)
                    };
                    *$next.add(i as usize) = momentum;
                    if $nesterov != 0 {
                        gradient + (momentum * ($mu as $t) + zero)
                    } else {
                        momentum
                    }
                };
                *$out.add(i as usize) = weight + (direction * (-$lr as $t) + zero);
                i += $stride;
            }
        }};
    }

    #[kernel]
    pub unsafe fn sgd_update_f32(
        output: *mut f32,
        next_momentum: *mut f32,
        parameter: *const f32,
        gradient: *const f32,
        previous: *const f32,
        param_view: View,
        grad_view: View,
        prev_view: View,
        count: u64,
        lr: f64,
        momentum: f64,
        grad_scale: f64,
        decay: f64,
        nesterov: u32,
    ) {
        let start = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        unsafe {
            update!(
                f32,
                output,
                next_momentum,
                parameter,
                gradient,
                previous,
                param_view,
                grad_view,
                prev_view,
                count,
                lr,
                momentum,
                grad_scale,
                decay,
                nesterov,
                start,
                stride
            );
        }
    }

    #[kernel]
    pub unsafe fn sgd_update_f64(
        output: *mut f64,
        next_momentum: *mut f64,
        parameter: *const f64,
        gradient: *const f64,
        previous: *const f64,
        param_view: View,
        grad_view: View,
        prev_view: View,
        count: u64,
        lr: f64,
        momentum: f64,
        grad_scale: f64,
        decay: f64,
        nesterov: u32,
    ) {
        let start = thread::index_1d().get() as u64;
        let stride =
            u64::from(uniform::grid_dim_x().get()) * u64::from(uniform::block_dim_x().get());
        unsafe {
            update!(
                f64,
                output,
                next_momentum,
                parameter,
                gradient,
                previous,
                param_view,
                grad_view,
                prev_view,
                count,
                lr,
                momentum,
                grad_scale,
                decay,
                nesterov,
                start,
                stride
            );
        }
    }
}
