# 五层架构与原语协议

[目录](README.md) · [数学定义](design.md) · [SSA 规范](ir.md) · [运行时](execution.md)

| 层 | 设计选择 | 交付边界 |
| --- | --- | --- |
| 数学 | JAX 风格 Direct Linearization + Transposition | 一套原语线性化规则，一套线性指令转置规则 |
| 语言 | Rust ADT、Trait、Typestate、Ownership | 区分值域、验证状态和资源所有者 |
| 编译 | MLIR / Cranelift 风格的轻量 SSA | Arena、显式操作数、验证、变换与 lowering，首期自建 IR 即可 |
| 执行 | PyTorch 风格 Eager Runtime | Tensor 操作立即返回主值，按需记录实际路径，管理设备、存储和梯度槽 |
| 用户 | 函数式与命令式 API | Rust 公开实现，PyO3 委托同一实现并映射 Python 树、回调、异常与句柄 |

## 两条入口如何汇合

```text
Eager   → 每次执行原语时调用线性化规则 → 主值 y、残差 r、增量构造的 L
Staging → 遍历 Program 调用同一规则   → 主值程序 P(x) = (y,r)、线性程序 L

L → verify → 已验证的 L → 直接应用或转置后应用 → 解释执行 / 编译执行
```

Eager 每次调用原语就追加一段线性指令。Staging 对一般 SSA 中的指令应用同一规则，生成产出主值和残差的程序以及引用残差槽的线性程序。两者的差别在于何时拿到具体值。后端只需要实现原始张量运算和线性指令的执行或降级。

## Rust 如何表达边界

以下示意省略错误转换和生命周期参数。

```rust
trait Interpreter {
    type Value;
    fn apply(&mut self, op: &Op, args: &[Self::Value])
        -> Result<Vec<Self::Value>, Error>;
}

enum Tangent<V> {
    NoTangent,
    Zero(TangentSpec),
    Dense(V),
}

struct Linearized<B: Backend> {
    program: Arc<VerifiedLinearProgram>,
    residuals: ResidualEnv<B>,
}
```

- 内建 `Op` 采用枚举和穷尽匹配，扩展指令携带注册身份与版本。后端和常用解释器可以静态组合，如 `Jvp<Eager<Cpu>>`、`Batch<Jvp<Staging>>`。动态嵌套、Python 回调与插件在注册边界使用类型擦除，复用同一规则。
- 公共张量保持简单，例如 `Tensor<B>`。shape、dtype、设备实例和批轴映射在运行时检查。用不同 newtype 区分 `ValueId`、`ResidualId`、`TangentId`、`StorageId` 和 `TraceId`。跨 arena 身份仍由构造器或验证器检查。
- 作用域借用约束 Rust tracer，动态句柄校验调用身份与有效期。RAII 在正常返回、错误和 panic 时恢复上下文。逃出作用域的合法结果只包含已封装的程序和环境。树遍历可用关联类型，按需要再加入 GAT、派生宏或静态 rank。
- 符号零携带切空间规格，可消去加零和无贡献的路径。`NoTangent` 表示该位置没有切空间，例如整数索引。未使用的浮点输入仍有切空间。原语缺失规则必须报错。

## 增加一个原语

| 注册项 | 必须回答的问题 |
| --- | --- |
| 签名和抽象求值 | 输入、属性、输出个数、shape、dtype、设备、可微位置和副作用是什么？ |
| 主值实现 | 哪些设备有内核或可用分解？抽象求值能否独立完成？ |
| 直接线性化 | 读取哪些输入和输出？按活跃性保存哪些残差，向受限 builder 发出哪些指令？ |
| 批量化和降级 | 逻辑轴如何映射？哪些解释器、编译后端和高阶组合可用？ |
| 诊断和测试 | 边界点如何处理？哪些情况明确拒绝？双端能力查询与真实调用是否一致？ |

例如 `mul(a,b)` 对活跃的 `da` 发出 `Scale(save(b),da)`，对活跃的 `db` 对称处理，必要时先显式广播。复合操作可分解到已注册原语。只有扩充线性指令集才需要新增对应转置和验证规则。

`custom_jvp` 需能表示成受检线性程序才能自动转置。仅提供 `custom_vjp` 时，以显式反向扩展边界调用用户规则，单独声明可用变换。缺少前向规则时拒绝 JVP，缺少可追踪实现时拒绝相应高阶或编译请求。验证器无法证明任意外部回调的数学正确性。
