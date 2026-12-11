# 有界方向初筛结论

三项均未通过事先锁定的门槛。保存以下小试结果，当前不扩展模型、不追加搜索。原 KBS、ParityGNN 与已结项试验未改动。

| 方向 | 初筛结果 | 主要证据 |
|---|---|---|
| 关系级剪枝 | 未通过 | YelpChi 的验证选择为去 R-T-R、Full、去 R-T-R，去 R-T-R 的热 P95 下降 21.5%，对应两次测试 AP 增益 +0.00145、+0.00526。Amazon 验证三次保留 Full。删边最多虽使两图热 P95 分别下降 69.6%、69.2%，但 YelpChi AP 损失 0.02969–0.03240、Amazon 损失 0.01672–0.02091。 |
| 固定预算横向审计 | 未通过 | ULB/Worldline 上固定 GBDT 的 AP 在两窗明显高于逻辑回归（0.649/0.479、0.767/0.611），同 top 1% 的命中却是 47/49、65/65。排名差异未达到预先定义的重复且至少 5 个命中门槛。逻辑回归的固定阈值在两窗均超预算，但它在同预算下也没有重复达到至少领先 5 个命中的门槛。 |
| 同一强文本头的低内存缓存 | 未通过 | 对两份已验证的归档向量，int8 缓存使进程峰值 RSS 下降 31.8% 和 33.3%，四个固定掩码的准确率和 macro F1 均满足容差；计入真实按批读取和解码后，热 P95 分别上涨 37.9% 和 55.0%，超过 +10% 上限。 |

## 解释范围

- 第一项实测 AMD EPYC 9V74 云 CPU 单线程、完整图 CSR 聚合。冷测为进程内读取 MAT 与构建 CSR，OS 文件页缓存未清空。热测跳过整条关系的载入和聚合，基准 Full 与历史 YelpChi 封存分数一致。分离轻量控制器另测 RSS，减少首次进程继承高水位的干扰。两个数据集均有既往标签使用，Amazon 新划分只作探索。DGraph-Fin 已记录多个接触边类型，可作为将来的真实不同图候选。本轮实用门槛已失败，因此未启用第三图及其测试标签。 [DGraph 官方实现](https://github.com/DGraphXinye/DGraphFin_baseline)
- 第二项下载校验通过 OpenML 发布方的 MD5，使用其静态 PCA 特征和两个不重叠时间窗。两窗共用同一训练期和验证期。固定容量与锁定阈值分别测量，阈值下额外复核多出的命中不计作同容量优势。问题是同一支付队列的指标与实际容量，区别于 KBS 的冻结关系消融与逐节点路由。 [OpenML 元数据](https://www.openml.org/api/v1/json/data/1597)
- 第三项的两份 Qwen3 向量和原始 NPZ 均通过归档的四个 LFS SHA-256 校验，保留前两个原始划分。四个固定文本头都在预设 40 次迭代上限停止并报告未收敛。两个存储臂共用同一组权重。这是既定文本头的服务开销检查，未比较最优文本预测器。标量压缩已有成熟先例。 [公开先行实现](https://huggingface.co/blog/embedding-quantization)

## 复算入口

- [剪枝锁定](01-pruning-lock.md) · [评估脚本](pruning.py) · [AP、构建与热延迟](01-pruning-results.json) · [独立进程峰值](01-pruning-fresh-rss.json)
- [预算审计锁定](02-audit-lock.md) · [评估脚本](budget_audit.py) · [两窗汇总](02-audit-results.json)
- [文本缓存锁定](03-text-cache-lock.md) · [评估脚本](text_cache.py) · [逐划分和系统汇总](03-text-cache-results.json)

运行脚本时设置 `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`。三个实验分别运行 `python -B pruning.py`、`python -B budget_audit.py` 与 `python -B text_cache.py prepare` 后再运行 `python -B text_cache.py benchmark`。按脚本所示路径提供对应版本的数据和冻结资产。仓库仅收录协议、代码和公开汇总。
