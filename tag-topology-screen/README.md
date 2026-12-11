# 冻结文本与真实拓扑错例审计

**两图初筛未通过。** Amazon-Ratings 上真实共购边三套划分均改善准确率，平均相对验证选择的纯文本头 +2.983 pp，相对三种保度图平均 +3.584 pp，相对同容量纯文本 +3.038 pp。该图纯文本只有约 40% 准确率，属于标题信号有限的设定。Cornell 文本头准确率 61.9%–69.0%，真实图平均相对文本 0.000 pp、相对保度图 +3.175 pp、相对同容量文本 −0.794 pp。虽然 Cornell 有两个划分同时超过文本和保度图，汇总错例修正与损失相等，因此未过线。

Amazon 三套划分汇总修正 1,902/11,085 次文本判错、破坏 1,354/7,284 次文本判对。按发行类名，最大的净修正出现在 Rating 5.0（+413）和 Rating 4.0（+200），Rating 4.5 净损失 109。度 3–5 和 ≥6 的测试节点分别净修正 +323、+225；分母见逐划分报告。Cornell 汇总修正 9/43、破坏 9/83；degree 1–2 净 −4，degree 3–5 净 +3，degree ≥6 净 +1。Cornell 的 project 与 faculty 各净修正 3 次，其他类别抵消。计数以测试节点在划分中的出现为单位，不能解释为互异节点数或因果效应。两图各自划分共享节点。

所有验证候选均在上限 1500 次之前收敛。Amazon 最多 444 次，Cornell 最多 50 次。三种保度图均逐节点验证度，且没有自环或重边。Amazon 原边保留 0.064%–0.082%，Cornell 原边保留约 17.3%–19.4%，反映此次小图的随机对照仍含部分真实边。验证选择与资产哈希先提交，测试入口随后运行一次。Cornell 没有可证实的独立留出使用账本。没有复活 SemanticRouted、调整门槛或扩展模型。

## 复算

把公开文件按 [资产表](ASSETS.md) 的 SHA-256 与脚本文件名放在运行目录。依赖 Python、NumPy、SciPy、scikit-learn、tokenizers、onnxruntime，实测版本记录在验证清单。Amazon 采用产品标题并删除显式评分，Cornell 删除 URL 和显式标签字段；不使用历史向量或原始表格特征。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B screen.py validate
python -B screen.py test --validation-sha256 <本地已封存清单的SHA256> --validation-commit <预先保存的清单提交>
```

实际验证清单 SHA-256 为 `182ede196efd38bd9464e0dca47bfff6ea90341b915bb8464eed0d929bc190bf`，先行提交为 `8a09161fdd424258bae3f1ad686a1b358bf881a7`。因 ONNX、BLAS 构建差异，重新生成权重和向量的字节哈希可能不同，需使用本次本地验证清单。两条命令分别创建验证工件和一次性测试汇总。代码不会发布节点原文、向量、标签或逐点预测。

[锁定方案](PROTOCOL.md) · [验证封存](validation-lock.json) · [逐划分指标、混淆翻转与度箱](test-report.json)
