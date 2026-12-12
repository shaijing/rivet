# CPU 算子差距表

由 bench/check_autograd_matrix.py 从 Rust 注册表生成。设备列依次为前向和一、二、三阶反向的能力声明。✓ 表示已声明，× 表示未声明，— 表示该名称没有设备条目。

SSA 列的 ✓ 表示两种精度下，选定签名的主值、直接线性化、双转置、JVP、VJP、vmap 及一至三阶方向导数均通过 JAX CPU 对照。空白表示没有该脚本的执行证据。缺失反向声明的行也包括离散操作、随机抽样和构造函数。

| 操作 | F32 | F64 | SSA |
| --- | --- | --- | --- |
| `abs` | ✓✓✓✓ | ✓✓✓✓ |  |
| `acos` | ✓✓✓✓ | ✓✓✓✓ |  |
| `acosh` | ✓✓✓✓ | ✓✓✓✓ |  |
| `adaptive_avg_pool2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `adaptive_max_pool2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `add` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `add_scalar` | ✓✓✓✓ | ✓✓✓✓ |  |
| `addbmm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `addmm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `addmv` | ✓✓✓✓ | ✓✓✓✓ |  |
| `addr` | ✓✓✓✓ | ✓✓✓✓ |  |
| `advanced_index` | ✓✓✓✓ | ✓✓✓✓ |  |
| `affine` | ✓✓✓✓ | ✓✓✓✓ |  |
| `all` | ×××× | ×××× |  |
| `all_close` | ✓××× | ✓××× |  |
| `any` | ×××× | ×××× |  |
| `arange` | ✓××× | ✓××× |  |
| `argsort` | ✓××× | ✓××× |  |
| `argtopk` | ✓××× | ✓××× |  |
| `argwhere` | ✓××× | ✓××× |  |
| `asin` | ✓✓✓✓ | ✓✓✓✓ |  |
| `asinh` | ✓✓✓✓ | ✓✓✓✓ |  |
| `atan` | ✓✓✓✓ | ✓✓✓✓ |  |
| `atan2` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `atanh` | ✓✓✓✓ | ✓✓✓✓ |  |
| `avg_pool2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `baddbmm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `batch_addmv` | ✓✓✓✓ | ✓✓✓✓ |  |
| `batch_mv` | ✓✓✓✓ | ✓✓✓✓ |  |
| `batch_triangular_solve` | ✓✓✓✓ | ✓✓✓✓ |  |
| `batch_triangular_solve_vector` | ✓✓✓✓ | ✓✓✓✓ |  |
| `batched_addmm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `bessel_jn` | ✓✓✓✓ | ✓✓✓✓ |  |
| `bessel_yn` | ✓✓✓✓ | ✓✓✓✓ |  |
| `beta` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `betainc` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `bincount` | ×××× | ×××× |  |
| `bitwise_and` | ×××× | ×××× |  |
| `bitwise_left_shift` | ×××× | ×××× |  |
| `bitwise_not` | ×××× | ×××× |  |
| `bitwise_or` | ×××× | ×××× |  |
| `bitwise_right_shift` | ×××× | ×××× |  |
| `bitwise_xor` | ×××× | ×××× |  |
| `broadcast_add` | ✓✓✓✓ | ✓✓✓✓ |  |
| `broadcast_as` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `broadcast_div` | ✓✓✓✓ | ✓✓✓✓ |  |
| `broadcast_left` | ✓✓✓✓ | ✓✓✓✓ |  |
| `broadcast_matmul` | ✓✓✓✓ | ✓✓✓✓ |  |
| `broadcast_mul` | ✓✓✓✓ | ✓✓✓✓ |  |
| `broadcast_pow` | ✓✓✓✓ | ✓✓✓✓ |  |
| `broadcast_sub` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cartesian_grid` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cast` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `cat` | ✓✓✓✓ | ✓✓✓✓ |  |
| `categorical` | ✓××× | ✓××× |  |
| `ceil` | ✓××× | ✓××× |  |
| `cholesky` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cholesky_solve` | ✓✓✓✓ | ✓✓✓✓ |  |
| `chunk` | ✓✓✓✓ | ✓✓✓✓ |  |
| `clamp` | ✓✓✓✓ | ✓✓✓✓ |  |
| `clamp_max` | ✓✓✓✓ | ✓✓✓✓ |  |
| `clamp_min` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cond` | — | — | ✓ |
| `contains_nan` | ✓××× | ✓××× |  |
| `contiguous` | ✓✓✓✓ | ✓✓✓✓ |  |
| `conv1d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `conv2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `conv_transpose1d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `conv_transpose2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `copy` | ✓✓✓✓ | ✓✓✓✓ |  |
| `copy_many_to` | ✓✓✓✓ | ✓✓✓✓ |  |
| `copy_to` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cos` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `cosh` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cosine_similarity` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cov` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cross` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cummax` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cummin` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cumprod` | ✓✓✓✓ | ✓✓✓✓ |  |
| `cumsum` | ✓✓✓✓ | ✓✓✓✓ |  |
| `deg2rad` | ✓✓✓✓ | ✓✓✓✓ |  |
| `dequantize` | ×××× | ×××× |  |
| `det` | ✓✓✓✓ | ✓✓✓✓ |  |
| `diag` | ✓✓✓✓ | ✓✓✓✓ |  |
| `diagonal` | ✓✓✓✓ | ✓✓✓✓ |  |
| `digamma` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `div` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `div_scalar` | ✓✓✓✓ | ✓✓✓✓ |  |
| `dot` | ✓✓✓✓ | ✓✓✓✓ |  |
| `eig` | ✓✓✓✓ | ✓✓✓✓ |  |
| `eigh` | ✓✓✓✓ | ✓✓✓✓ |  |
| `eigvalsh` | ✓✓✓✓ | ✓✓✓✓ |  |
| `einsum` | ✓✓✓✓ | ✓✓✓✓ |  |
| `elu` | ✓✓✓✓ | ✓✓✓✓ |  |
| `embedding` | ✓✓✓✓ | ✓✓✓✓ |  |
| `erf` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `erfc` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `erfinv` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `exp` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `expand` | ✓✓✓✓ | ✓✓✓✓ |  |
| `expm1` | ✓✓✓✓ | ✓✓✓✓ |  |
| `eye` | ✓××× | ✓××× |  |
| `fft` | ✓✓✓✓ | ✓✓✓✓ |  |
| `fft_complex` | ✓✓✓✓ | ✓✓✓✓ |  |
| `flatten` | ✓✓✓✓ | ✓✓✓✓ |  |
| `flatten_all` | ✓✓✓✓ | ✓✓✓✓ |  |
| `flatten_from` | ✓✓✓✓ | ✓✓✓✓ |  |
| `flatten_to` | ✓✓✓✓ | ✓✓✓✓ |  |
| `flip` | ✓✓✓✓ | ✓✓✓✓ |  |
| `floor` | ✓××× | ✓××× |  |
| `floor_divide` | ✓××× | ✓××× |  |
| `fmod` | ✓××× | ✓××× |  |
| `fold` | ✓✓✓✓ | ✓✓✓✓ |  |
| `fold2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `force_contiguous` | ✓✓✓✓ | ✓✓✓✓ |  |
| `full` | ✓××× | ✓××× |  |
| `full_like` | ✓××× | ✓××× |  |
| `gamma` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `gather` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `gather_nd` | ✓✓✓✓ | ✓✓✓✓ |  |
| `gelu` | ✓✓✓✓ | ✓✓✓✓ |  |
| `gelu_erf` | ✓✓✓✓ | ✓✓✓✓ |  |
| `get` | ✓✓✓✓ | ✓✓✓✓ |  |
| `get_on_dim` | ✓✓✓✓ | ✓✓✓✓ |  |
| `gram` | ✓✓✓✓ | ✓✓✓✓ |  |
| `gram_update` | ✓✓✓✓ | ✓✓✓✓ |  |
| `grid_sample_2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `histogram` | ✓××× | ✓××× |  |
| `hypot` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `ifft` | ✓✓✓✓ | ✓✓✓✓ |  |
| `index_add` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `index_select` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `interpolate1d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `interpolate2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `inverse` | ✓✓✓✓ | ✓✓✓✓ |  |
| `irfft` | ✓✓✓✓ | ✓✓✓✓ |  |
| `is_close` | ✓××× | ✓××× |  |
| `is_finite` | ✓××× | ✓××× |  |
| `is_inf` | ✓××× | ✓××× |  |
| `is_nan` | ✓××× | ✓××× |  |
| `iter_dim` | ✓✓✓✓ | ✓✓✓✓ |  |
| `layer_norm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `leaky_relu` | ✓✓✓✓ | ✓✓✓✓ |  |
| `lengths_to_mask` | ×××× | ×××× |  |
| `lgamma` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `linspace` | ✓××× | ✓××× |  |
| `log` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `log1p` | ✓✓✓✓ | ✓✓✓✓ |  |
| `log_ndtr` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `log_softmax` | ✓✓✓✓ | ✓✓✓✓ |  |
| `log_sum_exp` | ✓✓✓✓ | ✓✓✓✓ |  |
| `log_sum_exp_dims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `log_sum_exp_keepdim` | ✓✓✓✓ | ✓✓✓✓ |  |
| `logical_and` | ×××× | ×××× |  |
| `logical_not` | ×××× | ×××× |  |
| `logical_or` | ×××× | ×××× |  |
| `logical_xor` | ×××× | ×××× |  |
| `logspace` | ✓××× | ✓××× |  |
| `lstsq` | ✓✓✓✓ | ✓✓✓✓ |  |
| `lu` | ✓✓✓✓ | ✓✓✓✓ |  |
| `mask_fill` | ✓✓✓✓ | ✓✓✓✓ |  |
| `mask_select` | ✓✓✓✓ | ✓✓✓✓ |  |
| `masked_mean` | ✓✓✓✓ | ✓✓✓✓ |  |
| `masked_softmax` | ✓✓✓✓ | ✓✓✓✓ |  |
| `masked_sum` | ✓✓✓✓ | ✓✓✓✓ |  |
| `matmul` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `matrix_copy` | ✓✓✓✓ | ✓✓✓✓ |  |
| `matrix_exp` | ✓✓✓✓ | ✓✓✓✓ |  |
| `matrix_power` | ✓✓✓✓ | ✓✓✓✓ |  |
| `max` | ✓✓✓✓ | ✓✓✓✓ |  |
| `max_pool2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `max_with_indices` | ✓✓✓✓ | ✓✓✓✓ |  |
| `maximum` | ✓✓✓✓ | ✓✓✓✓ |  |
| `mean` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `mean_all` | ✓✓✓✓ | ✓✓✓✓ |  |
| `mean_dims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `mean_keepdim` | ✓✓✓✓ | ✓✓✓✓ |  |
| `median` | ✓✓✓✓ | ✓✓✓✓ |  |
| `median_with_indices` | ✓✓✓✓ | ✓✓✓✓ |  |
| `meshgrid` | ✓✓✓✓ | ✓✓✓✓ |  |
| `min` | ✓✓✓✓ | ✓✓✓✓ |  |
| `min_with_indices` | ✓✓✓✓ | ✓✓✓✓ |  |
| `minimum` | ✓✓✓✓ | ✓✓✓✓ |  |
| `movedim` | ✓✓✓✓ | ✓✓✓✓ |  |
| `movedims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `mul` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `mul_scalar` | ✓✓✓✓ | ✓✓✓✓ |  |
| `multinomial` | ✓××× | ✓××× |  |
| `mv` | ✓✓✓✓ | ✓✓✓✓ |  |
| `nan_max` | ✓✓✓✓ | ✓✓✓✓ |  |
| `nan_mean` | ✓✓✓✓ | ✓✓✓✓ |  |
| `nan_min` | ✓✓✓✓ | ✓✓✓✓ |  |
| `nan_sum` | ✓✓✓✓ | ✓✓✓✓ |  |
| `nan_to_num` | ✓✓✓✓ | ✓✓✓✓ |  |
| `narrow` | ✓✓✓✓ | ✓✓✓✓ |  |
| `neg` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `nonzero` | ✓××× | ✓××× |  |
| `norm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `norm_l1` | ✓✓✓✓ | ✓✓✓✓ |  |
| `normalize` | ✓✓✓✓ | ✓✓✓✓ |  |
| `one_hot` | ×××× | ×××× |  |
| `one_hot_fill` | ×××× | ×××× |  |
| `outer` | ✓✓✓✓ | ✓✓✓✓ |  |
| `pad` | ✓✓✓✓ | ✓✓✓✓ |  |
| `pad_constant` | ✓✓✓✓ | ✓✓✓✓ |  |
| `pad_sequence` | ✓✓✓✓ | ✓✓✓✓ |  |
| `pad_with_same` | ✓✓✓✓ | ✓✓✓✓ |  |
| `pad_with_zeros` | ✓✓✓✓ | ✓✓✓✓ |  |
| `percentile` | ✓✓✓✓ | ✓✓✓✓ |  |
| `permute` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `pinv` | ✓✓✓✓ | ✓✓✓✓ |  |
| `polygamma` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `pow` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `powf` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `powi` | ✓✓✓✓ | ✓✓✓✓ |  |
| `powi_scalar` | ✓✓✓✓ | ✓✓✓✓ |  |
| `prod` | ✓✓✓✓ | ✓✓✓✓ |  |
| `qr` | ✓✓✓✓ | ✓✓✓✓ |  |
| `quantile` | ✓✓✓✓ | ✓✓✓✓ |  |
| `quantize` | ✓××× | ✓××× |  |
| `quantize_dynamic` | ✓××× | ✓××× |  |
| `rad2deg` | ✓✓✓✓ | ✓✓✓✓ |  |
| `rand` | ✓××× | ✓××× |  |
| `rand_like` | ✓××× | ✓××× |  |
| `randint` | ×××× | ×××× |  |
| `randn` | ✓××× | ✓××× |  |
| `randn_like` | ✓××× | ✓××× |  |
| `randperm` | ✓××× | ✓××× |  |
| `rdiv_scalar` | ✓✓✓✓ | ✓✓✓✓ |  |
| `recip` | ✓✓✓✓ | ✓✓✓✓ |  |
| `relu` | ✓✓✓✓ | ✓✓✓✓ |  |
| `remainder` | ✓××× | ✓××× |  |
| `repeat` | ✓✓✓✓ | ✓✓✓✓ |  |
| `repeat_dim` | ✓✓✓✓ | ✓✓✓✓ |  |
| `repeat_interleave` | ✓✓✓✓ | ✓✓✓✓ |  |
| `repeat_interleave_counts` | ✓✓✓✓ | ✓✓✓✓ |  |
| `reshape` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `reshape_infer` | ✓✓✓✓ | ✓✓✓✓ |  |
| `rfft` | ✓✓✓✓ | ✓✓✓✓ |  |
| `rms_norm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `roll` | ✓✓✓✓ | ✓✓✓✓ |  |
| `roll_dims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `round` | ✓××× | ✓××× |  |
| `round_to` | ✓××× | ✓××× |  |
| `rsqrt` | ✓✓✓✓ | ✓✓✓✓ |  |
| `rsub_scalar` | ✓✓✓✓ | ✓✓✓✓ |  |
| `scatter` | ✓✓✓✓ | ✓✓✓✓ |  |
| `scatter_add` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `scatter_nd` | ✓✓✓✓ | ✓✓✓✓ |  |
| `select_assign` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sigmoid` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `sign` | ✓××× | ✓××× |  |
| `silu` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sin` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `sinh` | ✓✓✓✓ | ✓✓✓✓ |  |
| `slice` | ✓✓✓✓ | ✓✓✓✓ |  |
| `slice_assign` | ✓✓✓✓ | ✓✓✓✓ |  |
| `slice_fill` | ✓✓✓✓ | ✓✓✓✓ |  |
| `slice_scatter` | ✓✓✓✓ | ✓✓✓✓ |  |
| `slice_scatter0` | ✓✓✓✓ | ✓✓✓✓ |  |
| `slogdet` | ✓✓✓✓ | ✓✓✓✓ |  |
| `softmax` | ✓✓✓✓ | ✓✓✓✓ |  |
| `softplus` | ✓✓✓✓ | ✓✓✓✓ |  |
| `solve` | ✓✓✓✓ | ✓✓✓✓ |  |
| `solve_with_options` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sort` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sort_with_indices` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sparse_solve` | ✓✓✓✓ | ✓✓✓✓ |  |
| `split` | ✓✓✓✓ | ✓✓✓✓ |  |
| `split_with_sizes` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sqrt` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `square` | ✓✓✓✓ | ✓✓✓✓ |  |
| `squeeze` | ✓✓✓✓ | ✓✓✓✓ |  |
| `squeeze_all` | ✓✓✓✓ | ✓✓✓✓ |  |
| `squeeze_dims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `stack` | ✓✓✓✓ | ✓✓✓✓ |  |
| `stack_padded` | ✓✓✓✓ | ✓✓✓✓ |  |
| `std` | ✓✓✓✓ | ✓✓✓✓ |  |
| `std_mean` | ✓✓✓✓ | ✓✓✓✓ |  |
| `stft` | ✓✓✓✓ | ✓✓✓✓ |  |
| `stop_gradient` | — | — | ✓ |
| `sub` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `sub_scalar` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sum` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `sum_all` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sum_dims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `sum_keepdim` | ✓✓✓✓ | ✓✓✓✓ |  |
| `svd` | ✓✓✓✓ | ✓✓✓✓ |  |
| `svdvals` | ✓✓✓✓ | ✓✓✓✓ |  |
| `swap_dims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `switch` | — | — | ✓ |
| `symmetric_matmul` | ✓✓✓✓ | ✓✓✓✓ |  |
| `symmetric_matmul_with_side` | ✓✓✓✓ | ✓✓✓✓ |  |
| `symmetric_mv` | ✓✓✓✓ | ✓✓✓✓ |  |
| `symmetric_rank1_update` | ✓✓✓✓ | ✓✓✓✓ |  |
| `symmetric_rank2_update` | ✓✓✓✓ | ✓✓✓✓ |  |
| `symmetric_rank2k_update` | ✓✓✓✓ | ✓✓✓✓ |  |
| `t` | ✓✓✓✓ | ✓✓✓✓ |  |
| `take` | ✓✓✓✓ | ✓✓✓✓ |  |
| `tan` | ✓✓✓✓ | ✓✓✓✓ |  |
| `tanh` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
| `tensordot` | ✓✓✓✓ | ✓✓✓✓ |  |
| `tensordot_axes` | ✓✓✓✓ | ✓✓✓✓ |  |
| `to_device` | ✓✓✓✓ | ✓✓✓✓ |  |
| `to_mask` | ✓××× | ✓××× |  |
| `topk` | ✓✓✓✓ | ✓✓✓✓ |  |
| `topk_with_indices` | ✓✓✓✓ | ✓✓✓✓ |  |
| `trace` | ✓✓✓✓ | ✓✓✓✓ |  |
| `transpose` | ✓✓✓✓ | ✓✓✓✓ |  |
| `triangular_matmul` | ✓✓✓✓ | ✓✓✓✓ |  |
| `triangular_matmul_with_options` | ✓✓✓✓ | ✓✓✓✓ |  |
| `triangular_mv` | ✓✓✓✓ | ✓✓✓✓ |  |
| `triangular_solve` | ✓✓✓✓ | ✓✓✓✓ |  |
| `triangular_solve_with_options` | ✓✓✓✓ | ✓✓✓✓ |  |
| `tril` | ✓✓✓✓ | ✓✓✓✓ |  |
| `tril_mask` | ✓××× | ✓××× |  |
| `triu` | ✓✓✓✓ | ✓✓✓✓ |  |
| `triu_mask` | ✓××× | ✓××× |  |
| `trunc` | ✓××× | ✓××× |  |
| `unfold` | ✓✓✓✓ | ✓✓✓✓ |  |
| `unique_with_counts` | ✓××× | ✓××× |  |
| `unsqueeze` | ✓✓✓✓ | ✓✓✓✓ |  |
| `unsqueeze_dims` | ✓✓✓✓ | ✓✓✓✓ |  |
| `upsample_bilinear2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `upsample_nearest1d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `upsample_nearest2d` | ✓✓✓✓ | ✓✓✓✓ |  |
| `var` | ✓✓✓✓ | ✓✓✓✓ |  |
| `var_mean` | ✓✓✓✓ | ✓✓✓✓ |  |
| `vector_norm` | ✓✓✓✓ | ✓✓✓✓ |  |
| `view` | ✓✓✓✓ | ✓✓✓✓ |  |
| `view_infer` | ✓✓✓✓ | ✓✓✓✓ |  |
| `where_cond` | ✓✓✓✓ | ✓✓✓✓ |  |
| `zeta` | ✓✓✓✓ | ✓✓✓✓ | ✓ |
