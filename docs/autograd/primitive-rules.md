# Primitive 规则覆盖表

由 `PrimitiveRegistry.matrix_markdown()` 生成。✓ 表示已注册规则。具体签名、嵌套区域和设备仍可能受限。Native 与 CUDA 两列检查降级规则，不启动编译器或设备。

| Primitive | Arity | Infer | JVP | VJP | vmap | Jet | Partial evaluation | Effects | Native | CUDA |
|---|---:|---|---|---|---|---|---|---|---|---|
| `add` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `atan2` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `bessel_jn` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | no CUDA math kernel |
| `bessel_yn` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | no CUDA math kernel |
| `beta_density` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `betainc` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `broadcast` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `cast` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `checkpoint` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Runtime | Checkpoint | ✓ | ✓ |
| `cond` | region | ✓ | ✓ | ✓ | ✓ | ✓ | Runtime | Branch | requires interpreted control flow | no CUDA control-flow lowering |
| `constant` | 0 | ✓ | ✓ | ✓ | requires enclosing input | requires enclosing input | Fold | Pure | ✓ | ✓ |
| `cos` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `custom_jvp` | region | ✓ | ✓ | ✓ | ✓ | ✓ | Runtime | Pure | ✓ | ✓ |
| `custom_vjp` | region | ✓ | requires higher-order support | ✓ | ✓ | requires higher-order support | Runtime | Pure | ✓ | ✓ |
| `digamma` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `div` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `erf` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `erfc` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `erfinv` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `exp` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `first_order_only` | region | ✓ | higher derivatives disabled | higher derivatives disabled | ✓ | higher derivatives disabled | Runtime | Pure | ✓ | ✓ |
| `for` | region | ✓ | ✓ | ✓ | ✓ | no loop series rule | Runtime | Loop | ✓ | no CUDA control-flow lowering |
| `gamma` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | no CUDA math kernel |
| `gather` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `hypot` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `index_add` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `index_add` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `index_select` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `lgamma` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | no CUDA math kernel |
| `log` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `log_ndtr` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `log_ndtr_remainder` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `log_ndtr_slope` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `loop_guard` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Runtime | Guard | requires interpreted control flow | no CUDA control-flow lowering |
| `loop_index` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Runtime | Guard | requires interpreted control flow | no CUDA control-flow lowering |
| `lt` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `matmul` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `mean` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `mul` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `neg` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `permute` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `polygamma` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
| `positive_lgamma` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | no CUDA math kernel |
| `pow` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `powf` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `random_normal` | 0 | ✓ | ✓ | ✓ | requires explicit randomness policy | requires enclosing input | Runtime | Random | ✓ | no CUDA random stream lowering |
| `random_uniform` | 0 | ✓ | ✓ | ✓ | requires explicit randomness policy | requires enclosing input | Runtime | Random | ✓ | no CUDA random stream lowering |
| `reshape` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `scalar` | 0 | ✓ | ✓ | ✓ | requires enclosing input | requires enclosing input | Fold | Pure | ✓ | ✓ |
| `scan` | region | ✓ | ✓ | ✓ | ✓ | no loop series rule | Runtime | Loop | ✓ | no CUDA control-flow lowering |
| `scatter_add` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `scatter_add` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `sigmoid` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `sin` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `sqrt` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `stop_gradient` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `sub` | 2 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `sum` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `switch` | region | ✓ | ✓ | ✓ | ✓ | ✓ | Runtime | Branch | requires interpreted control flow | no CUDA control-flow lowering |
| `tanh` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | ✓ | ✓ |
| `while` | region | ✓ | ✓ | ✓ | ✓ | no loop series rule | Runtime | Loop | ✓ | no CUDA control-flow lowering |
| `zeta` | 1 | ✓ | ✓ | ✓ | ✓ | ✓ | Fold | Pure | no native math symbol | no CUDA math kernel |
