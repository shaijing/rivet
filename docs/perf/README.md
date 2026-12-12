# 性能报告

[文档首页](../README.md) · [流水线 IR](../pipeline-ir.md)

各报告对应特定提交和测试环境。比较结果前请核对硬件、构建配置、线程数和输入规模。

| 主题 | 报告 |
| --- | --- |
| 基线与张量布局 | [初始基线](baseline-023ed68.md) · [CPU 张量布局](cpu-tensor-layouts.md) |
| 流水线与优化 | [DAG](pipeline-dag.md) · [语义重写](semantic-ir-rewrite.md) · [公共子表达式与规范化](ir-cse-canonicalization.md) · [算子融合](phase3-fusions.md) |
| 运行时 | [热点路径](runtime-hotpath-p0.md) · [任务分块](runtime-hotpath-chunk-sizing.md) |
| 视觉处理 | [解码缓存](decoded-cache-views.md) · [兼容 torchvision 的变换](torchvision-compatible-transforms.md) |
| 自动微分 | [接入前基线](../autograd/baseline.md) · [验收与对照](../autograd/validation.md) |
