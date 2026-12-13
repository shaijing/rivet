use cuda_host::cuda_module;

#[cuda_module]
mod reduction_kernels {
    use super::super::{View, position};
    use cuda_device::{device, kernel, shared::SharedArray, thread, uniform};

    #[device]
    fn prefer_candidate(a: f64, a_pos: u64, b: f64, b_pos: u64, minimum: bool) -> bool {
        if a.is_nan() != b.is_nan() {
            b.is_nan()
        } else if a == b || a.is_nan() {
            b_pos < a_pos
        } else if minimum {
            b < a
        } else {
            b > a
        }
    }

    #[kernel]
    pub unsafe fn sum_f32(out: *mut f32, a: *const f32, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                let mut accumulator = 0.0;
                let mut j = lane as u64;
                while j < width {
                    accumulator += *a.add(position(&x, base + j * inner)) as f64;
                    j += 256;
                }
                *values.add(lane) = accumulator;
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    if lane < step {
                        *values.add(lane) += *values.add(lane + step);
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values) as f32;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn mean_f32(out: *mut f32, a: *const f32, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                let mut accumulator = 0.0;
                let mut j = lane as u64;
                while j < width {
                    accumulator += *a.add(position(&x, base + j * inner)) as f64;
                    j += 256;
                }
                *values.add(lane) = accumulator;
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    if lane < step {
                        *values.add(lane) += *values.add(lane + step);
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values / width as f64) as f32;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn min_f32(out: *mut f32, a: *const f32, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f32, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, true) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            true,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values) as f32;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn max_f32(out: *mut f32, a: *const f32, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f32, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, false) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            false,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values) as f32;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn argmin_f32(
        out: *mut i64,
        a: *const f32,
        x: View,
        n: u64,
        width: u64,
        inner: u64,
    ) {
        unsafe {
            static mut VALUES: SharedArray<f32, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, true) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            true,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*positions) as i64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn argmax_f32(
        out: *mut i64,
        a: *const f32,
        x: View,
        n: u64,
        width: u64,
        inner: u64,
    ) {
        unsafe {
            static mut VALUES: SharedArray<f32, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, false) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            false,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*positions) as i64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn sum_f64(out: *mut f64, a: *const f64, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                let mut accumulator = 0.0;
                let mut j = lane as u64;
                while j < width {
                    accumulator += *a.add(position(&x, base + j * inner)) as f64;
                    j += 256;
                }
                *values.add(lane) = accumulator;
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    if lane < step {
                        *values.add(lane) += *values.add(lane + step);
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values) as f64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn mean_f64(out: *mut f64, a: *const f64, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                let mut accumulator = 0.0;
                let mut j = lane as u64;
                while j < width {
                    accumulator += *a.add(position(&x, base + j * inner)) as f64;
                    j += 256;
                }
                *values.add(lane) = accumulator;
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    if lane < step {
                        *values.add(lane) += *values.add(lane + step);
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values / width as f64) as f64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn min_f64(out: *mut f64, a: *const f64, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, true) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            true,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values) as f64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn max_f64(out: *mut f64, a: *const f64, x: View, n: u64, width: u64, inner: u64) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, false) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            false,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*values) as f64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn argmin_f64(
        out: *mut i64,
        a: *const f64,
        x: View,
        n: u64,
        width: u64,
        inner: u64,
    ) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, true) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            true,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*positions) as i64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }

    #[kernel]
    pub unsafe fn argmax_f64(
        out: *mut i64,
        a: *const f64,
        x: View,
        n: u64,
        width: u64,
        inner: u64,
    ) {
        unsafe {
            static mut VALUES: SharedArray<f64, 256> = SharedArray::UNINIT;
            static mut POSITIONS: SharedArray<u64, 256> = SharedArray::UNINIT;
            let values = SharedArray::as_raw_mut_ptr(&raw mut VALUES);
            let positions = SharedArray::as_raw_mut_ptr(&raw mut POSITIONS);
            let global = thread::index_1d().get();
            let lane = global % 256;
            let mut row = (global / 256) as u64;
            let row_step = u64::from(uniform::grid_dim_x().get());
            while row < n {
                let base = (row / inner) * width * inner + row % inner;
                if (lane as u64) < width {
                    let mut best_pos = lane as u64;
                    let mut best = *a.add(position(&x, base + best_pos * inner));
                    let mut j = best_pos + 256;
                    while j < width {
                        let candidate = *a.add(position(&x, base + j * inner));
                        if prefer_candidate(best as f64, best_pos, candidate as f64, j, false) {
                            best = candidate;
                            best_pos = j;
                        }
                        j += 256;
                    }
                    *values.add(lane) = best;
                    *positions.add(lane) = best_pos;
                }
                thread::sync_threads();
                let mut step = 128;
                while step != 0 {
                    let other = lane + step;
                    if lane < step && (other as u64) < width {
                        let candidate = *values.add(other);
                        let candidate_pos = *positions.add(other);
                        if prefer_candidate(
                            *values.add(lane) as f64,
                            *positions.add(lane),
                            candidate as f64,
                            candidate_pos,
                            false,
                        ) {
                            *values.add(lane) = candidate;
                            *positions.add(lane) = candidate_pos;
                        }
                    }
                    thread::sync_threads();
                    step /= 2;
                }
                if lane == 0 {
                    *out.add(row as usize) = (*positions) as i64;
                }
                thread::sync_threads();
                row += row_step;
            }
        }
    }
}

pub use reduction_kernels::*;
