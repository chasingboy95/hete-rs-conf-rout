# 资产实物核验

| 资产 | SHA-256 | 核验结果 |
|---|---|---|
| Yandex Amazon-Ratings 原版 | 4c3a3e3b9d9f6cba0fede4625a00aad8c5721c1a36ed771367f446763241c7dd | 与旧归档的边、标签、掩码和原表征一致。只用边、标签和掩码。 |
| HeTGB Amazon.npz | 86ad4b217818696793c4cd2cfe42570f0e58edbfb8ab13cfaa97017675633451 | 24,492 节点；标签按行和 93,050 条无向边按索引与 Yandex 一致。HeTGB 原掩码及表格向量不采用。 |
| HeTGB Cornell.npz | 9cbf7497d5bfaf5e66b177c11f8cef40bc956013199de2543ea15657b720f089 | 195 节点、283 条无向原边。发布版原始划分 92/61/42；补两套预定分层划分。195 条原始网页文本存在，194 条内容不同。 |
| Yandex Roman-Empire 原版 | a58ba741d123bf892fe5c872138d07463d75a2e9012360b8dd78ac2d4766d428 | 与旧归档的边、标签、掩码和原表征一致。未能核验旧向量逐行所用的原始上下文，不用于本轮。 |
| MiniLM ONNX AVX2 编码器 | b941bf19f1f1283680f449fa6a7336bb5600bdcd5f84d10ddc5cd72218a0fd21 | 公认句子文本编码器，在 CPU 直接使用已发布权重。 |
| MiniLM tokenizer | be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037 | 与 ONNX 固定在相同公开提交。 |

Amazon 的原文由产品名、销售排行、共购统计、评论统计、至多前五条评论的评分等字段拼成。实物 24,312 行出现评分标记，检测到 106,174 处 `rating:`；这与平均评分分类目标共享上游评分信息。所有 24,492 行都匹配产品名字段的起止位，12 个产品名带评分表达标记，编码前同样移除这些标记。产品标题本身仍可能暗示受欢迎度或口碑。旧向量可校验其文件哈希，无法从张量审计当时用了哪些字段，因此不补做旧向量的测试对照。

Cornell 的 class 标签来自基准人工分类。原文本未发现显式标签字段行，检测到 URL 的 7 行在输入中清理。自然页面身份描述保留。HeTGB 的节点下标以同一 NPZ 的数组行和边端点定义；不能恢复网页旧服务器上的独立抓取行账本。两图均无法排除通用编码器预训练曾见公开网页或商品标题。

[HeTGB 固定数据提交](https://huggingface.co/datasets/jinxi0219/HeTGB/tree/d4c6934fac1b6db76e3dd04f5bdab433c7a2f702) · [Yandex 固定提交](https://github.com/yandex-research/heterophilous-graphs/tree/a431395582e929d88271309716bea4fe24ce6318/data) · [MiniLM 固定权重](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41)
