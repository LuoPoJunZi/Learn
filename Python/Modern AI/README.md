# Python 现代 AI 原理案例

这个目录用纯 Python 标准库拆解现代生成式 AI 中常见的基础概念和推理优化方法。案例不会下载模型、不会调用在线 API，也不追求生产性能，重点是让初学者看清数据如何一步一步变化。

## 适合人群

- 已学过变量、列表、循环和函数的 Python 初学者。
- 听说过 Transformer、RAG、Tokenizer 或 LoRA，但不知道它们内部在做什么的人。
- 准备学习 NumPy、PyTorch、Transformers 等工具，希望先建立直觉的人。

## 学习目标

完成本目录后，你应该能够解释：

- 注意力为什么要计算 Query、Key、Value 和 Softmax 权重。
- RoPE 如何把位置写入向量旋转，分块注意力如何维护同一个 Softmax 结果。
- GQA 如何让多个 Query 头共享更少的 Key/Value 头。
- KV Cache 为什么能减少自回归生成中的重复计算。
- 推测解码如何让小模型先提议，再由目标模型成批验证。
- 分页 KV Cache 如何按块分配、回收和复用缓存空间。
- 分组 INT4 量化如何用低位整数和缩放因子近似浮点权重。
- BPE 如何把高频字符组合成子词 Token。
- RAG 为什么要先检索资料，再组织模型输入。
- LoRA 为什么能用两个低秩矩阵减少需要训练的参数。
- 稀疏 MoE 如何按 Token 选择少量专家，而不是激活全部参数。
- AI Agent 如何借助 ReAct 思考循环、工具 Schema 与结构化调度协同完成自主任务。
- DPO 为什么能拿掉独立奖励模型，直接在偏好对上实现端到端策略概率对齐。
- 测试时计算扩展（Scaling Law）如何通过长思考、多路采样投票与自我反思提升复杂推理上限。
- Mamba 选择性状态空间模型如何以 O(L) 线性时间与 O(1) 状态打破传统注意力显存瓶颈。
- 视觉多模态大模型 VLM 如何将图像切片为 Patch 向量并与文本 Token 进行统一跨模态注意力交互。
- 多头潜在注意力 MLA 如何通过低维潜在向量压缩 KV Cache 并按头恢复。
- 组相对策略优化 GRPO 为什么能省去 Critic 价值模型，在同题采样组内归一化优势值。
- A2A 协议如何通过 Agent Card 与任务状态机实现跨智能体安全委派与取消。

## 案例索引

| 顺序 | 案例 | 学习重点 | 依赖 |
| :--- | :--- | :--- | :--- |
| 1 | [缩放点积注意力](examples/scaled_dot_product_attention.py) | 相似度、缩放、Softmax、因果遮罩 | 标准库 |
| 2 | [分组查询注意力 GQA](examples/grouped_query_attention.py) | Query 头分组、KV 头共享、缓存量对比 | 标准库 |
| 3 | [KV Cache 自回归解码](examples/kv_cache_decode.py) | 前缀复用、投影次数、输出一致性 | 标准库 |
| 4 | [贪心推测解码](examples/speculative_greedy_decode.py) | 草稿提议、批量验证、拒绝纠正、结果一致性 | 标准库 |
| 5 | [分页 KV Cache](examples/paged_kv_cache.py) | 逻辑块表、物理块复用、内部碎片 | 标准库 |
| 6 | [INT4 分组权重量化](examples/int4_groupwise_quantization.py) | 量化、反量化、缩放因子、误差和存储估算 | 标准库 |
| 7 | [迷你 BPE Tokenizer](examples/mini_bpe_tokenizer.py) | 子词、词频、合并规则、编码 | 标准库 |
| 8 | [迷你 RAG 检索流程](examples/mini_rag_retrieval.py) | 本地知识库、TF-IDF、余弦相似度、上下文拼装 | 标准库 |
| 9 | [LoRA 低秩更新](examples/lora_low_rank_update.py) | 冻结原权重、低秩矩阵、参数量对比 | 标准库 |
| 10 | [稀疏 MoE 路由](examples/sparse_moe_routing.py) | Router、Top-k 专家、加权输出、稀疏激活 | 标准库 |
| 11 | [RoPE 旋转位置编码](examples/rotary_position_embedding.py) | 坐标对旋转、相对位置、长度与平移恒等式 | 标准库 |
| 12 | [在线 Softmax 分块注意力](examples/online_softmax_attention.py) | 最大值修正、分块累积、精确结果对比 | 标准库 |
| 13 | [AI Agent 与工具调用](examples/ai_agent_tool_calling.py) | ReAct 思考行动循环、JSON Schema 函数调用、MCP 协议思想 | 标准库 |
| 14 | [RLHF 到 DPO 对齐原理](examples/rlhf_to_dpo_alignment.py) | 偏好对、隐式策略奖励、对比损失、策略演变 | 标准库 |
| 15 | [测试时计算扩展与慢思考](examples/test_time_compute_scaling.py) | 推理算力 Scaling、Best-of-N、PRM 过程奖励、反思修正 | 标准库 |
| 16 | [Mamba 选择性状态空间模型](examples/mamba_state_space_model.py) | 经典 LTI SSM 衰减、输入依赖选择性扫描、O(L) 线性推断 | 标准库 |
| 17 | [视觉多模态大模型 VLM](examples/vlm_vision_language_model.py) | Patch 图像切片、模态投影器、统一注意力、动态分辨率 | 标准库 |
| 18 | [多头潜在注意力 MLA](examples/multi_head_latent_attention.py) | KV 低维潜在压缩、按头恢复、MHA/GQA/MLA 缓存对比 | 标准库 |
| 19 | [组相对策略优化 GRPO](examples/grpo_group_relative_policy.py) | 组内相对优势、零方差边界、裁剪目标、非负 KL 惩罚 | 标准库 |
| 20 | [A2A 多智能体协作协议](examples/a2a_agent_protocol.py) | Agent Card 能力发现、任务状态机、协议错误与任务失败分层 | 标准库 |
| 21 | [Gated DeltaNet-2 状态更新](examples/decoupled_delta_memory.py) | 独立擦除门、写入门与键向量干扰 | 标准库 |
| 22 | [多向量检索](examples/late_interaction.py) | 逐词余弦相似度、MaxSim 与前两名平均 | 标准库 |

案例 11、12 配有 [RoPE 与分块注意力中文讲解](ATTENTION_MECHANICS_GUIDE.md)，建议在案例 1 之后阅读，再与 GQA、KV Cache 对照。

案例 21 可以接在 Mamba 案例后阅读，从两维键和值手算状态更新。 [擦除门与写入门教程](DELTA_MEMORY_GUIDE.md)

## 工程专题：评测、协议与检索

- [多向量检索打分教程](LATE_INTERACTION_GUIDE.md)：从两行相似度表看懂为什么改变聚合方式会翻转排名。

- [Agent 评测入门](AGENT_EVALUATION_GUIDE.md)：固定用例、答案与过程分别计分、缺失记录检查和日志脱敏；配 [离线评测台](examples/agent_evaluation.py)，不调用真实模型。

- [MCP 工具协议与安全边界](MCP_TOOLS_GUIDE.md)：固定版本规范、工具发现与调用、结构化结果；配 [离线消息练习](examples/mcp_tool_messages.py)，不是可接入客户端的服务器。
- [混合检索与 RRF](HYBRID_RETRIEVAL_GUIDE.md)：多路排名融合、权重、统一文档 ID 与 Recall@K；配 [标准库实现](examples/reciprocal_rank_fusion.py)，不下载 Embedding 模型。
- [多头潜在注意力 MLA 原理入门](MLA_GUIDE.md)：KV Cache 低维潜在压缩、显存对比与矩阵吸收直觉；配 [标准库实现](examples/multi_head_latent_attention.py)。
- [组相对策略优化 GRPO 入门](GRPO_GUIDE.md)：对比 PPO/DPO/GRPO、组内相对优势与非负 KL 惩罚；配 [标准库实现](examples/grpo_group_relative_policy.py)。
- [A2A 多智能体协作协议入门](A2A_PROTOCOL_GUIDE.md)：与 MCP 互补的水平层协议、Agent Card 与任务状态机；配 [离线模拟器](examples/a2a_agent_protocol.py)。

以上专题在已有案例之上扩展，不替代原有源码；质量回归通过 [检索与协议测试](../../.github/scripts/tests/test_retrieval_and_protocol.py) 与 [2026 前沿 AI 离线测试](../../.github/scripts/tests/test_frontier_ai_2026.py) 验证。

## 如何运行

在仓库根目录执行：

```powershell
python "Python\Modern AI\examples\scaled_dot_product_attention.py"
python "Python\Modern AI\examples\grouped_query_attention.py"
python "Python\Modern AI\examples\kv_cache_decode.py"
python "Python\Modern AI\examples\speculative_greedy_decode.py"
python "Python\Modern AI\examples\paged_kv_cache.py"
python "Python\Modern AI\examples\int4_groupwise_quantization.py"
python "Python\Modern AI\examples\mini_bpe_tokenizer.py"
python "Python\Modern AI\examples\mini_rag_retrieval.py"
python "Python\Modern AI\examples\lora_low_rank_update.py"
python "Python\Modern AI\examples\sparse_moe_routing.py"
python "Python\Modern AI\examples\rotary_position_embedding.py"
python "Python\Modern AI\examples\online_softmax_attention.py"
python "Python\Modern AI\examples\ai_agent_tool_calling.py"
python "Python\Modern AI\examples\rlhf_to_dpo_alignment.py"
python "Python\Modern AI\examples\test_time_compute_scaling.py"
python "Python\Modern AI\examples\mamba_state_space_model.py"
python "Python\Modern AI\examples\vlm_vision_language_model.py"
python "Python\Modern AI\examples\multi_head_latent_attention.py"
python "Python\Modern AI\examples\grpo_group_relative_policy.py"
python "Python\Modern AI\examples\a2a_agent_protocol.py"
python "Python\Modern AI\examples\decoupled_delta_memory.py"
python "Python\Modern AI\examples\late_interaction.py"
```

这些脚本只使用标准库，不需要安装第三方依赖。

## 推荐阅读顺序

1. 先运行每个脚本，不修改代码，观察输入和输出。
2. 阅读 `main()`，先找到示例数据和程序主流程。
3. 再进入各个函数，理解一次计算是怎么完成的。
4. 每次只修改一个变量，例如注意力遮罩、BPE 合并次数、RAG 查询或 LoRA 秩。
5. 最后再使用 NumPy 或 PyTorch 重写矩阵计算，对比代码长度和运行效率。

## 重要边界

- 注意力案例只有单头前向计算，不含训练、位置编码和完整 Transformer 层。
- GQA 案例直接提供 Query/Key/Value 张量，不含真实投影层、批次和 GPU 内核。
- KV Cache 案例只计算一个注意力层的投影次数，不模拟多层缓存或显存搬运。
- 推测解码案例只演示贪心验证流程；生产框架会并行验证张量、维护缓存并支持更复杂的采样校正。
- 分页缓存案例保存的是 Token 标签，不是真实 Key/Value 张量，也不实现注意力内核或连续批处理调度。
- INT4 案例用教学尺寸做对称分组量化；它没有把 Python 整数真正压成 4 bit，也不代表特定硬件的速度。
- BPE 案例按字符教学，生产 Tokenizer 还会处理字节、Unicode、特殊 Token 和批量编码。
- RAG 案例使用 TF-IDF，不含向量数据库、Embedding 模型、重排序器或大语言模型调用。
- LoRA 案例使用预先给定的低秩矩阵，只演示前向更新和参数量，不包含反向传播。
- MoE 案例没有训练 Router、容量限制、负载均衡损失和跨设备专家并行。
- RoPE 案例只检查向量旋转性质，不包含模型训练、长上下文缩放或完整 Transformer。
- 分块注意力案例使用 CPU 循环展示在线 Softmax，不是 GPU FlashAttention 内核或性能基准。
- Agent 使用关键词路由、内存知识库和固定天气数据；不包含 LLM 调用、MCP 传输或完整的 JSON Schema 验证。计算器仅解释受限算术语法。
- DPO 在有限候选的归一化概率表上演示损失与更新，没有训练真实语言模型或奖励模型。
- 测试时计算案例使用合成算术题；ORM 真值和 PRM 标签只用于教学评分。修正器是该固定题目的规则复算器，票数占比不是校准置信度。
- SSM 使用手工参数、指数状态转移和一阶输入近似，没有训练 Mamba 网络或实现 GPU 并行扫描。
- VLM 只演示固定切片、线性投影与点积权重，没有视觉编码器训练、位置编码、因果掩码或回答生成，不能证明空间语义识别。
- MLA 案例演示低维潜在压缩与显式按头恢复，不包含 Decoupled RoPE、Query 低秩压缩或 GPU 矩阵吸收内核。
- GRPO 案例在 4 个离散候选回答的玩具概率表上演示组内优势归一化与策略更新，不包含真实自回归 Token 采样或分布式 RL 框架。
- A2A 案例为内存离线消息与状态机模拟器，不监听端口、不实现 HTTP/SSE 传输或 OAuth2 鉴权。

这些限制是刻意设计的。先理解最小闭环，再进入大型框架，会比直接面对数千行库代码更容易。

## 推荐修改点

- 把注意力案例的 `causal=True` 改为 `False`，观察每个 Token 能看到哪些位置。
- 把 GQA 的 KV 头从 2 个改成 1 个，观察映射和缓存比例。
- 增加 KV Cache 解码序列长度，比较重复投影次数如何增长。
- 把推测解码的 `block_size` 改成 1、2、4，比较验证次数和草稿拒绝数。
- 调整分页缓存的块大小和请求到达顺序，观察内部碎片与块复用。
- 把 INT4 案例的 `group_size` 改成 2 或 8，比较缩放因子开销和输出误差。
- 修改 BPE 语料和合并次数，观察词表如何变化。
- 给 RAG 知识库增加一篇文档，再提出能命中它的问题。
- 把 LoRA 的 `rank` 从 1 改为 2，并同步调整矩阵，比较参数量和输出。
- 把 MoE 的 `top_k` 从 2 改成 1，比较激活专家和混合输出。
- 给 RoPE 的两个位置同时加相同整数，检查相对点积是否保持一致。
- 修改分块注意力的 `block_size`，比较输出误差和每块保存的得分数量。

## 权威参考

- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- [GQA: Training Generalized Multi-Query Transformer Models](https://arxiv.org/abs/2305.13245)
- [Hugging Face Transformers: KV Cache Strategies](https://huggingface.co/docs/transformers/kv_cache)
- [Hugging Face Transformers: Assisted Decoding](https://huggingface.co/docs/transformers/assisted_decoding)
- [Fast Inference from Transformers via Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html)
- [Hugging Face Transformers: Paged Attention](https://huggingface.co/docs/transformers/paged_attention)
- [Efficient Memory Management for Large Language Model Serving with PagedAttention](https://arxiv.org/abs/2309.06180)
- [TorchAO Quantized Inference](https://docs.pytorch.org/ao/stable/workflows/inference.html)
- [Neural Machine Translation of Rare Words with Subword Units](https://aclanthology.org/P16-1162/)
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://papers.nips.cc/paper_files/paper/2020/hash/6b493230205f780e1bc26945df7481e5-Abstract.html)
- [LoRA: Low-Rank Adaptation of Large Language Models](https://openreview.net/forum?id=nZeVKeeFYf9)
- [Switch Transformers](https://www.jmlr.org/papers/v23/21-0998.html)
- [Mixtral of Experts](https://arxiv.org/abs/2401.04088)
- [RoFormer: Enhanced Transformer with Rotary Position Embedding](https://arxiv.org/abs/2104.09864)
- [FlashAttention: Fast and Memory-Efficient Exact Attention](https://arxiv.org/abs/2205.14135)

本目录代码是依据论文中的核心思想重新编写的原创教学实现，没有复制论文或外部仓库源码。

## 下一步

- [神经网络标准库示例](<../Neural Network/README.md>)
- [神经网络框架学习路线](<../Neural Network/FRAMEWORK_ROADMAP.md>)
- [Python 环境与依赖管理指南](../ENVIRONMENT_GUIDE.md)
