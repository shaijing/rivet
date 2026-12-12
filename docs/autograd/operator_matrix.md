# CPU 算子差距表

由 bench/validation/check_autograd_matrix.py 从 Rust 注册表生成。设备列依次为前向和一、二、三阶反向的能力声明。✓ 表示已声明，× 表示未声明，— 表示该名称没有设备条目。

[CPU 实测](../../tests/autograd/validation/autograd_backend_matrix.py)覆盖 339 个设备条目。其中 274 个 D 签名在 F32 和 F64 下执行主值、JVP、VJP、两样本 eager vmap、二三阶和错误种子拒绝。使用种子 428、831，核对跨精度主值、JVP 和 VJP 全部分量，并以 F64 逐分量中心差分核对两个方向的导数。另检查正反向内积、显式堆叠和立方和损失沿直线的一至三阶导数。要求正反向结果一致且非零，F64 另与上一阶的中心差分比较。直接线性化要求局部转置列表为空、基向量行数为零。eager vmap 使用公开的逐样本回调语义。

另有 65 个 F 条目只验证主值，包括以整数或掩码作为输入的操作和固定种子随机重放。取整、符号和余数等九项另验证 JVP 明确拒绝。各行按公开调用签名记分。内部别名和形状变体通过相应公开表达式验证，未追踪设备内部分派。分解和多输出操作只选受测分量，分位数按约定输出 F64。

SSA 列的 ✓ 表示两种精度下，选定签名的主值、直接线性化、双转置、JVP、非均匀种子 VJP、vmap 及一至三阶方向导数均通过 JAX CPU 对照，并拒绝错误种子。空白表示没有该脚本的 SSA 执行证据。核对命令为 `python bench/validation/check_autograd_matrix.py --check`，依赖 pytest、NumPy 和 [JAX 参考环境](jax_inventory.md)。

| 操作 | F32 | F64 | CPU 实测 | SSA |
| --- | --- | --- | --- | --- |
| `abs` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `acos` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `acosh` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `adaptive_avg_pool2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `adaptive_max_pool2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `add` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `add_scalar` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `addbmm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `addmm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `addmv` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `addr` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `advanced_index` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `affine` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `all` | ×××× | ×××× | F |  |
| `all_close` | ✓××× | ✓××× | F |  |
| `any` | ×××× | ×××× | F |  |
| `arange` | ✓××× | ✓××× | F |  |
| `argmax` | ✓××× | ✓××× | F |  |
| `argmin` | ✓××× | ✓××× | F |  |
| `argsort` | ✓××× | ✓××× | F |  |
| `argtopk` | ✓××× | ✓××× | F |  |
| `argwhere` | ✓××× | ✓××× | F |  |
| `asin` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `asinh` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `atan` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `atan2` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `atanh` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `avg_pool2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `baddbmm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `batch_addmv` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `batch_mv` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `batch_triangular_solve` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `batch_triangular_solve_vector` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `batched_addmm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `bessel_jn` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `bessel_yn` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `beta` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `betainc` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `bincount` | ×××× | ×××× | F |  |
| `bitwise_and` | ×××× | ×××× | F |  |
| `bitwise_left_shift` | ×××× | ×××× | F |  |
| `bitwise_not` | ×××× | ×××× | F |  |
| `bitwise_or` | ×××× | ×××× | F |  |
| `bitwise_right_shift` | ×××× | ×××× | F |  |
| `bitwise_xor` | ×××× | ×××× | F |  |
| `broadcast_add` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `broadcast_as` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `broadcast_div` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `broadcast_left` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `broadcast_matmul` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `broadcast_mul` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `broadcast_pow` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `broadcast_sub` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cartesian_grid` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cast` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `cat` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `categorical` | ✓××× | ✓××× | F |  |
| `ceil` | ✓××× | ✓××× | F |  |
| `cholesky` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cholesky_solve` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `chunk` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `clamp` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `clamp_max` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `clamp_min` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cond` | — | — | — | ✓ |
| `contains_nan` | ✓××× | ✓××× | F |  |
| `contiguous` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `conv1d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `conv2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `conv_transpose1d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `conv_transpose2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `copy` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `copy_many_to` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `copy_to` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cos` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `cosh` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cosine_similarity` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cov` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cross` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cummax` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cummin` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cumprod` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `cumsum` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `deg2rad` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `dequantize` | ×××× | ×××× | F |  |
| `det` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `diag` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `diagonal` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `digamma` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `div` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `div_scalar` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `dot` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `eig` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `eigh` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `eigvalsh` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `einsum` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `elu` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `embedding` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `eq` | ✓××× | ✓××× | F |  |
| `erf` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `erfc` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `erfinv` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `exp` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `expand` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `expm1` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `eye` | ✓××× | ✓××× | F |  |
| `fft` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `fft_complex` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `flatten` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `flatten_all` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `flatten_from` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `flatten_to` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `flip` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `floor` | ✓××× | ✓××× | F |  |
| `floor_divide` | ✓××× | ✓××× | F |  |
| `fmod` | ✓××× | ✓××× | F |  |
| `fold` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `fold2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `force_contiguous` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `full` | ✓××× | ✓××× | F |  |
| `full_like` | ✓××× | ✓××× | F |  |
| `gamma` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `gather` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `gather_nd` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `ge` | ✓××× | ✓××× | F |  |
| `gelu` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `gelu_erf` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `get` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `get_on_dim` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `gram` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `gram_update` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `grid_sample_2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `gt` | ✓××× | ✓××× | F |  |
| `histogram` | ✓××× | ✓××× | F |  |
| `hypot` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `ifft` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `index_add` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `index_select` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `interpolate1d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `interpolate2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `inverse` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `irfft` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `is_close` | ✓××× | ✓××× | F |  |
| `is_finite` | ✓××× | ✓××× | F |  |
| `is_inf` | ✓××× | ✓××× | F |  |
| `is_nan` | ✓××× | ✓××× | F |  |
| `iter_dim` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `layer_norm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `le` | ✓××× | ✓××× | F |  |
| `leaky_relu` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `lengths_to_mask` | ×××× | ×××× | F |  |
| `lgamma` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `linspace` | ✓××× | ✓××× | F |  |
| `log` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `log1p` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `log_ndtr` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `log_softmax` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `log_sum_exp` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `log_sum_exp_dims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `log_sum_exp_keepdim` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `logical_and` | ×××× | ×××× | F |  |
| `logical_not` | ×××× | ×××× | F |  |
| `logical_or` | ×××× | ×××× | F |  |
| `logical_xor` | ×××× | ×××× | F |  |
| `logspace` | ✓××× | ✓××× | F |  |
| `lstsq` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `lt` | ✓××× | ✓××× | F |  |
| `lu` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `mask_fill` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `mask_select` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `masked_mean` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `masked_softmax` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `masked_sum` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `matmul` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `matrix_copy` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `matrix_exp` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `matrix_power` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `max` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `max_pool2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `max_with_indices` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `maximum` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `mean` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `mean_all` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `mean_dims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `mean_keepdim` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `median` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `median_with_indices` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `meshgrid` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `min` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `min_with_indices` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `minimum` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `movedim` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `movedims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `mul` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `mul_scalar` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `multinomial` | ✓××× | ✓××× | F |  |
| `mv` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `nan_max` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `nan_mean` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `nan_min` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `nan_sum` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `nan_to_num` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `narrow` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `ne` | ✓××× | ✓××× | F |  |
| `neg` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `nonzero` | ✓××× | ✓××× | F |  |
| `norm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `norm_l1` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `normalize` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `one_hot` | ×××× | ×××× | F |  |
| `one_hot_fill` | ×××× | ×××× | F |  |
| `outer` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `pad` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `pad_constant` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `pad_sequence` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `pad_with_same` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `pad_with_zeros` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `percentile` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `permute` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `pinv` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `polygamma` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `pow` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `powf` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `powi` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `powi_scalar` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `prod` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `qr` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `quantile` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `quantize` | ✓××× | ✓××× | F |  |
| `quantize_dynamic` | ✓××× | ✓××× | F |  |
| `rad2deg` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `rand` | ✓××× | ✓××× | F |  |
| `rand_like` | ✓××× | ✓××× | F |  |
| `randint` | ×××× | ×××× | F |  |
| `randn` | ✓××× | ✓××× | F |  |
| `randn_like` | ✓××× | ✓××× | F |  |
| `randperm` | ✓××× | ✓××× | F |  |
| `rdiv_scalar` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `recip` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `relu` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `remainder` | ✓××× | ✓××× | F |  |
| `repeat` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `repeat_dim` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `repeat_interleave` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `repeat_interleave_counts` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `reshape` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `reshape_infer` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `rfft` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `rms_norm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `roll` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `roll_dims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `round` | ✓××× | ✓××× | F |  |
| `round_to` | ✓××× | ✓××× | F |  |
| `rsqrt` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `rsub_scalar` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `scatter` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `scatter_add` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `scatter_nd` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `select_assign` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sigmoid` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `sign` | ✓××× | ✓××× | F |  |
| `silu` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sin` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `sinh` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `slice` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `slice_assign` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `slice_fill` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `slice_scatter` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `slice_scatter0` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `slogdet` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `softmax` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `softplus` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `solve` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `solve_with_options` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sort` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sort_with_indices` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sparse_solve` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `split` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `split_with_sizes` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sqrt` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `square` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `squeeze` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `squeeze_all` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `squeeze_dims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `stack` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `stack_padded` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `std` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `std_mean` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `stft` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `stop_gradient` | — | — | — | ✓ |
| `sub` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `sub_scalar` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sum` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `sum_all` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sum_dims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `sum_keepdim` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `svd` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `svdvals` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `swap_dims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `switch` | — | — | — | ✓ |
| `symmetric_matmul` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `symmetric_matmul_with_side` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `symmetric_mv` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `symmetric_rank1_update` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `symmetric_rank2_update` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `symmetric_rank2k_update` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `t` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `take` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `tan` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `tanh` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
| `tensordot` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `tensordot_axes` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `to_device` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `to_mask` | ✓××× | ✓××× | F |  |
| `topk` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `topk_with_indices` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `trace` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `transpose` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `triangular_matmul` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `triangular_matmul_with_options` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `triangular_mv` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `triangular_solve` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `triangular_solve_with_options` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `tril` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `tril_mask` | ✓××× | ✓××× | F |  |
| `triu` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `triu_mask` | ✓××× | ✓××× | F |  |
| `trunc` | ✓××× | ✓××× | F |  |
| `unfold` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `unique_with_counts` | ✓××× | ✓××× | F |  |
| `unsqueeze` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `unsqueeze_dims` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `upsample_bilinear2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `upsample_nearest1d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `upsample_nearest2d` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `var` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `var_mean` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `vector_norm` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `view` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `view_infer` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `where_cond` | ✓✓✓✓ | ✓✓✓✓ | D |  |
| `zeta` | ✓✓✓✓ | ✓✓✓✓ | D | ✓ |
