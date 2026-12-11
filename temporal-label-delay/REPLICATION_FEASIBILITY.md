# 时间滞后课题的独立复验可行性

**状态：归档，待可靠的独立数据。** Elliptic++ 的 2 步延迟档净找回 +10／+1／0，+11 中的 10 个来自第一窗；0 和 4 步合计分别为 −28 和 −5。末窗图组每档 193/194 个复核名额落在未知类别。该结果不足以支持立项。保留原协议、诊断与结果，未进行第二轮拟合。 [原始汇总](report.json)

## IEEE-CIS / Vesta

- [官方 Kaggle 数据页](https://www.kaggle.com/competitions/ieee-fraud-detection/data) 将许可标为受竞赛规则约束，公开下载界面要求登录并接受规则。在可访问工作区未找到已授权的官方文件或已配置的 Kaggle 凭据。未接受条款、尝试下载受限文件或使用第三方转载。也无法实测各窗正例支持或历史覆盖。
- `TransactionDT` 是相对于未公开基准日期的时间差。支持用相对顺序做前推切分，并始终按同一时间值成组处理。若使用自然天，先核验实物时间单位，再以一天为预定单位做 0/2/4 天模拟。公开带标签的 `train_transaction.csv` 用于向前切分，公开竞赛 test 不含 `isFraud`。未验证真实标签到达时点。
- 当前交易可解释的候选是金额、产品类别和交易行所带的卡类别与账单区域字段。卡和区域的匿名组合只作为重复交易代理，可能碰撞或漂移，不能当持卡人 ID。若取得合法原件，同一组当笔字段进入双基线；历史一侧只加先前已结束桶中复合代理的计数和距最近观测的时间。排除含义或统计时点不清的 C/D/M/V 与 identity 表。复合代理缺字段时记录为无法链接，不把缺失拼成一个共享实体。 [发布字段说明](https://www.kaggle.com/competitions/ieee-fraud-detection/data) · [字段背景](https://developer.nvidia.com/blog/leveraging-machine-learning-to-detect-fraud-tips-to-developing-a-winning-kaggle-solution/)

## 无需接受竞赛规则的替代核验

| 候选 | 本次未采用的原因 |
|---|---|
| ULB/Worldline | 真实刷卡样本，公开字段仅相对时间、金额、类别和 28 个 PCA 分量，缺可验证链接代理，且只有两天。 [发布目录](https://berd-platform.de/records/qcqqe-g6q16) |
| DGraph-Fin / Fin2 | 前者只有关系时间。后者发布节点时间，但公开说明不足以核实它对应预测、标签生效或特征快照，且任务以用户为单位。 [官方说明](https://dgraph.xinye.com/dataset) |
| Elliptic2 | 边有时间，公开标签只在子图层面，无法直接替代单笔交易与其标签。 [论文 §2.2](https://arxiv.org/html/2404.19109) |
| 公开银行演示推理日志 | 有绝对接收时间，但样本是演示 API 提交，且真值核验受既有模型报警选择影响。 [数据论文](https://pmc.ncbi.nlm.nih.gov/articles/PMC13519252/) |

未发现同时满足合规可用、单笔标签时点清楚、具备可追溯历史连接和足够时间跨度的公开替代。只有第二份样本的事前固定窗中显示可复现的净增量或延迟交互，才重新考虑立项。当前无权限请求或参数搜索。
