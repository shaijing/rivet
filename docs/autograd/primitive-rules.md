# Primitive rule coverage

Generated from the Rust registry by `bench/validation/check_primitive_rules.py`. Each cell shows a registered algorithm, ✓ for coverage without a separate selector, or a restriction. A declaration can still depend on the signature, nested regions and device. Use `PrimitiveDefinition.query()` to check a concrete program.

## Transform probes

| Transform | Signature check |
|---|---|
| `infer` | Validate the inferred input and output specifications. |
| `execute` | Validate the executable program without running tensor kernels. |
| `linearize` | Build a linear map at the supplied primal signature. |
| `jvp` | Construct and validate a forward derivative program. |
| `vjp` | Construct and validate a reverse derivative program. |
| `grad` | Differentiate a single scalar result. |
| `vmap` | Map a leading axis of size two with implicit randomness disabled. |
| `jet` | Build a second-order Taylor program with factorial scaling. |
| `partial_eval` | Partition alternating known inputs with both save and recompute policies. |
| `effects` | Collect program effects, including nested regions. |
| `native` | Check native lowering without invoking a compiler. |
| `cuda` | Check CUDA lowering without requiring a driver or device. |
| `compile` | Invoke the native compiler, including host toolchain checks. |

`compile` is opt-in and excluded from automatic probes and coverage columns.

## Registered primitives

| Primitive | Arity | Version | infer | execute | linearize | jvp | vjp | grad | vmap | jet | partial_eval | effects | native | cuda |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `abs` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `acos` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `acosh` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `add` | 2 | 1 | Binary | ✓ | Direct | Direct | ✓ | ✓ | Binary | Sum | Fold | Pure | kernel | kernel |
| `asin` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `asinh` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `atan` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `atan2` | 2 | 1 | Binary | ✓ | Diagonal | Diagonal | ✓ | ✓ | Binary | Chain | Fold | Pure | kernel | kernel |
| `atanh` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `bessel_jn` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | no CUDA math kernel |
| `bessel_yn` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | no CUDA math kernel |
| `beta_density` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `betainc` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `broadcast` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Broadcast | Linear | Fold | Pure | kernel | kernel |
| `cast` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Unary | Linear | Fold | Pure | kernel | kernel |
| `checkpoint` | 1 | 1 | Specific | ✓ | Checkpoint | Checkpoint | ✓ | ✓ | Checkpoint | Inline | Runtime | Checkpoint | inline | inline |
| `cond` | region | 1 | Specific | ✓ | Branch | Branch | ✓ | ✓ | Branch | Branch | Runtime | Branch | requires interpreted control flow | no CUDA control-flow lowering |
| `constant` | 0 | 1 | Specific | ✓ | Zero | Zero | ✓ | ✓ | requires enclosing input | requires enclosing input | Fold | Pure | kernel | kernel |
| `contiguous` | 1 | 1 | Preserve | ✓ | Direct | Direct | ✓ | ✓ | Unary | Linear | Fold | Pure | kernel | kernel |
| `copy` | 1 | 1 | Preserve | ✓ | Direct | Direct | ✓ | ✓ | Unary | Linear | Fold | Pure | kernel | kernel |
| `cos` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `cosh` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `custom_jvp` | region | 1 | Specific | ✓ | Custom | Custom | ✓ | ✓ | Custom | Custom | Runtime | Pure | inline | inline |
| `custom_vjp` | region | 1 | Specific | ✓ | requires higher-order support | requires higher-order support | ✓ | ✓ | Custom | requires higher-order support | Runtime | Pure | inline | inline |
| `deg2rad` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `device_copy` | 1 | 1 | Specific | ✓ | Direct | DeviceCopy | ✓ | ✓ | Unary | Linear | Runtime | Transfer | device transfers require interpreter | device transfers require interpreter |
| `digamma` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `div` | 2 | 1 | Binary | ✓ | Diagonal | Diagonal | ✓ | ✓ | Binary | Quotient | Fold | Pure | kernel | kernel |
| `eq` | 2 | 1 | Binary | ✓ | Zero | Zero | ✓ | ✓ | Binary | Zero | Fold | Pure | kernel | kernel |
| `erf` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `erfc` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `erfinv` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `exp` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `expm1` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `factor` | 1 | 1 | Specific | ✓ | Factor | Factor | ✓ | ✓ | Unary | no matrix series rule | Runtime | Pure | matrix function requires interpreter | matrix function requires interpreter |
| `factor_jvp` | 2 | 1 | Specific | ✓ | first-order matrix derivative | first-order matrix derivative | first-order matrix derivative | first-order matrix derivative | Factor | no matrix series rule | Runtime | Pure | matrix function requires interpreter | matrix function requires interpreter |
| `factor_vjp` | 2 | 1 | Specific | ✓ | first-order matrix derivative | first-order matrix derivative | first-order matrix derivative | first-order matrix derivative | Factor | no matrix series rule | Runtime | Pure | matrix function requires interpreter | matrix function requires interpreter |
| `first_order_only` | region | 1 | Specific | ✓ | higher derivatives disabled | higher derivatives disabled | higher derivatives disabled | higher derivatives disabled | Custom | higher derivatives disabled | Runtime | Pure | inline | inline |
| `floor` | 1 | 1 | Preserve | ✓ | Zero | Zero | ✓ | ✓ | Unary | Zero | Fold | Pure | kernel | kernel |
| `for` | region | 1 | Specific | ✓ | Loop | Loop | ✓ | ✓ | Loop | no loop series rule | Runtime | Loop | host | no CUDA control-flow lowering |
| `force_contiguous` | 1 | 1 | Preserve | ✓ | Direct | Direct | ✓ | ✓ | Unary | Linear | Fold | Pure | kernel | kernel |
| `gamma` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | no CUDA math kernel |
| `gather` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Index | Linear | Fold | Pure | kernel | kernel |
| `ge` | 2 | 1 | Binary | ✓ | Zero | Zero | ✓ | ✓ | Binary | Zero | Fold | Pure | kernel | kernel |
| `hypot` | 2 | 1 | Binary | ✓ | Diagonal | Diagonal | ✓ | ✓ | Binary | Chain | Fold | Pure | kernel | kernel |
| `index_add` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Index | Linear | Fold | Pure | kernel | kernel |
| `index_add` | 2 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | IndexedAdd | Sum | Fold | Pure | kernel | kernel |
| `index_select` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Index | Linear | Fold | Pure | kernel | kernel |
| `le` | 2 | 1 | Binary | ✓ | Zero | Zero | ✓ | ✓ | Binary | Zero | Fold | Pure | kernel | kernel |
| `lgamma` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | no CUDA math kernel |
| `log` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `log1p` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `log_ndtr` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `log_ndtr_remainder` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `log_ndtr_slope` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `loop_guard` | 2 | 1 | Specific | ✓ | Guard | Guard | ✓ | ✓ | Guard | Guard | Runtime | Guard | requires interpreted control flow | no CUDA control-flow lowering |
| `loop_index` | 1 | 1 | Preserve | ✓ | Zero | Zero | ✓ | ✓ | Unary | Zero | Runtime | Guard | requires interpreted control flow | no CUDA control-flow lowering |
| `lt` | 2 | 1 | Binary | ✓ | Zero | Zero | ✓ | ✓ | Binary | Zero | Fold | Pure | kernel | kernel |
| `matmul` | 2 | 1 | Matrix | ✓ | Matrix | Bilinear | ✓ | ✓ | Matrix | Product | Fold | Pure | kernel | kernel |
| `max` | 1 | 1 | Specific | ✓ | Diagonal | Diagonal | ✓ | ✓ | Reduce | Chain | Fold | Pure | kernel | kernel |
| `maximum` | 2 | 1 | Binary | ✓ | Diagonal | Diagonal | ✓ | ✓ | Binary | Chain | Fold | Pure | kernel | kernel |
| `mean` | 1 | 1 | Specific | ✓ | Diagonal | Diagonal | ✓ | ✓ | Reduce | Linear | Fold | Pure | kernel | kernel |
| `min` | 1 | 1 | Specific | ✓ | Diagonal | Diagonal | ✓ | ✓ | Reduce | Chain | Fold | Pure | kernel | kernel |
| `minimum` | 2 | 1 | Binary | ✓ | Diagonal | Diagonal | ✓ | ✓ | Binary | Chain | Fold | Pure | kernel | kernel |
| `mul` | 2 | 1 | Binary | ✓ | Direct | Bilinear | ✓ | ✓ | Binary | Product | Fold | Pure | kernel | kernel |
| `ne` | 2 | 1 | Binary | ✓ | Zero | Zero | ✓ | ✓ | Binary | Zero | Fold | Pure | kernel | kernel |
| `neg` | 1 | 1 | Preserve | ✓ | Direct | Direct | ✓ | ✓ | Unary | Linear | Fold | Pure | kernel | kernel |
| `permute` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Permute | Linear | Fold | Pure | kernel | kernel |
| `polygamma` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
| `positive_lgamma` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | no CUDA math kernel |
| `pow` | 2 | 1 | Binary | ✓ | Diagonal | Diagonal | ✓ | ✓ | Binary | Chain | Fold | Pure | kernel | kernel |
| `powf` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `rad2deg` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `random_normal` | 0 | 1 | Specific | ✓ | Zero | Zero | ✓ | ✓ | requires explicit randomness policy | requires enclosing input | Runtime | Random | host | no CUDA random stream lowering |
| `random_uniform` | 0 | 1 | Specific | ✓ | Zero | Zero | ✓ | ✓ | requires explicit randomness policy | requires enclosing input | Runtime | Random | host | no CUDA random stream lowering |
| `reshape` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Reshape | Linear | Fold | Pure | kernel | kernel |
| `scalar` | 0 | 1 | Specific | ✓ | Zero | Zero | ✓ | ✓ | requires enclosing input | requires enclosing input | Fold | Pure | kernel | kernel |
| `scan` | region | 1 | Specific | ✓ | Loop | Loop | ✓ | ✓ | Loop | no loop series rule | Runtime | Loop | host | no CUDA control-flow lowering |
| `scatter_add` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Index | Linear | Fold | Pure | kernel | kernel |
| `scatter_add` | 2 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | IndexedAdd | Sum | Fold | Pure | kernel | kernel |
| `sigmoid` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `sin` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `sinh` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `softplus` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `sqrt` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `stop_gradient` | 1 | 1 | Preserve | ✓ | Zero | Zero | ✓ | ✓ | Unary | Zero | Fold | Pure | kernel | kernel |
| `sub` | 2 | 1 | Binary | ✓ | Direct | Direct | ✓ | ✓ | Binary | Sum | Fold | Pure | kernel | kernel |
| `sum` | 1 | 1 | Specific | ✓ | Direct | Direct | ✓ | ✓ | Reduce | Linear | Fold | Pure | kernel | kernel |
| `switch` | region | 1 | Specific | ✓ | Branch | Branch | ✓ | ✓ | Branch | Branch | Runtime | Branch | requires interpreted control flow | no CUDA control-flow lowering |
| `tanh` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | kernel | kernel |
| `where_cond` | 3 | 1 | Specific | ✓ | Diagonal | Diagonal | ✓ | ✓ | Select | Chain | Fold | Pure | kernel | kernel |
| `while` | region | 1 | Specific | ✓ | Loop | Loop | ✓ | ✓ | Loop | no loop series rule | Runtime | Loop | host | no CUDA control-flow lowering |
| `zeta` | 1 | 1 | Preserve | ✓ | Diagonal | Diagonal | ✓ | ✓ | Unary | Chain | Fold | Pure | no native math symbol | no CUDA math kernel |
