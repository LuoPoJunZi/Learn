# 知识地图总览

这份地图帮助你理解仓库中各目录之间的关系。它回答一个问题：我现在学的东西，和其他目录有什么联系？

## 总体路线

```mermaid
flowchart TD
    A["Markdown: 写清楚"] --> B["GitHub: 保存和协作"]
    B --> C["Linux: 会用命令行和服务器"]
    C --> D["Python: 自动化和脚本"]
    D --> E["HTML: 修改网页"]
    D --> F["Matlab: 工程计算和算法"]
    D --> G["Mathematica: 符号计算和可视化"]
```

## 各目录定位

| 目录 | 主要解决的问题 | 学完后的能力 |
| :--- | :--- | :--- |
| `Markdown` | 如何写清楚文档 | 写 README、教程、学习笔记 |
| `Github` | 如何保存、协作和自动检查修改 | 提交、推送、分支、PR、CI |
| `Linux` | 如何使用命令行和服务器 | 文件操作、SSH、服务排查与权限加固 |
| `Python` | 如何写脚本并理解现代 AI 原理 | 文件处理、数据处理、小工具、AI 基础 |
| `HTML` | 如何修改网页和使用现代浏览器 API | 页面结构、样式、交互、原生组件 |
| `Matlab` | 如何做工程计算和算法实验 | 矩阵、绘图、现代计算、优化、神经网络 |
| `Mathematica` | 如何做符号计算和数学可视化 | 公式推导、微积分、图计算、机器学习 |
| `docs` | 如何组织学习过程 | 路线、练习、排错、复盘 |
| `.github/scripts` | 如何维护仓库文档与 CI 检查 | 检查链接、代码块、测试和 README |

## 按目标选择路线

### 我想写好项目文档

推荐路线：

1. [Markdown 学习导读](../Markdown/LEARNING_GUIDE.md)
2. [README 模板](../Markdown/examples/readme-template.md)
3. [文档整理规范](STYLE_GUIDE.md)
4. [GitHub 学习导读](../Github/LEARNING_GUIDE.md)

### 我想管理自己的代码仓库

推荐路线：

1. [GitHub 新手入门教程](../Github/README.md)
2. [GitHub 学习导读](../Github/LEARNING_GUIDE.md)
3. [新手常见问题排查手册](TROUBLESHOOTING.md)

### 我想能操作 VPS

推荐路线：

1. [Linux 学习导读](../Linux/LEARNING_GUIDE.md)
2. [Linux 完全新手地图](../Linux/docs/part0-newbie-map.md)
3. [VPS 操作安全清单](../Linux/docs/part4-vps-tools/4.2-vps-safety-checklist.md)
4. [Docker 容器极简入门](../Linux/docs/part4-vps-tools/4.3-docker-basics.md)
5. [systemd 服务沙箱与凭据管理](../Linux/docs/part2-system-admin/2.4-systemd-hardening.md)
6. [systemd Timers 替代传统 Cron](../Linux/docs/part2-system-admin/2.6-systemd-timers.md)

### 我想写自动化脚本

推荐路线：

1. [Python 学习导读](../Python/LEARNING_GUIDE.md)
2. [Python 基础教程](../Python/Basics/README.md)
3. [Auto_scripts 脚本索引](../Python/Auto_scripts/README.md)

### 我想更新日常代码开发方法

1. [当前代码教程精选](CURRENT_CODE_TUTORIALS.md)：核对来源、目标版本和学习顺序。
2. [uv 项目工作流](../Python/UV_WORKFLOW_GUIDE.md)：让环境与依赖可复现。
3. [Python 结构化并发](../Python/Modern%20Python/README.md)：观察任务失败、取消与清理。
4. [可靠 Fetch 请求](../HTML/Examples/reliable-fetch/README.md)：将错误处理与竞态保护落实到网页。

### 我想让已有脚本更可靠

1. [Python 3.15 迁移](../Python/Modern%20Python/PYTHON_315_MIGRATION_GUIDE.md)：核对编码、版本与回退。
2. [Agent 评测](../Python/Modern%20AI/AGENT_EVALUATION_GUIDE.md)：对比答案和工具过程，不只看成功演示。
3. [DuckDB 数据分析](../Python/Data%20Analysis/README.md)：用 SQL 汇总本地表格，再核对数据类型与结果。
4. [Polars 惰性查询](<../Python/Data Analysis/POLARS_LAZY_QUERY_GUIDE.md>)：查看同一份订单数据的查询优化过程。

### 我想做算法和建模

推荐路线：

1. [Matlab 学习导读](../Matlab/LEARNING_GUIDE.md)
2. [Matlab 示例运行指南](../Matlab/RUNNING_EXAMPLES.md)
3. [Python 多目标优化示例](<../Python/Multi-Objective Optimization/README.md>)
4. [Mathematica 学习导读](../Mathematica/LEARNING_GUIDE.md)

### 我想理解现代 AI 和计算方法

推荐路线：

1. [Python 现代 AI 原理案例](<../Python/Modern AI/README.md>)
2. [Matlab 现代计算案例](<../Matlab/Modern Computing/README.md>)
3. [Mathematica 可运行案例](../Mathematica/Examples/README.md)
4. [现代 Web API 实验台](../HTML/Examples/modern-web-apis/README.md)

工程实践延伸：[MCP 工具协议与安全边界](../Python/Modern%20AI/MCP_TOOLS_GUIDE.md)、[A2A 多智能体协作协议](../Python/Modern%20AI/A2A_PROTOCOL_GUIDE.md)、[RRF 混合检索](../Python/Modern%20AI/HYBRID_RETRIEVAL_GUIDE.md)、[CSS @scope 组件边界](../HTML/Examples/scoped-css/README.md)、[Temporal 日期时间 API](../HTML/Examples/temporal-api/README.md)。

按具体问题深入：

| 想理解的问题 | 学习入口 |
| :--- | :--- |
| 注意力如何知道位置，如何分块保持同一个结果 | [Python RoPE 与分块注意力](<../Python/Modern AI/ATTENTION_MECHANICS_GUIDE.md>) |
| 如何把长上下文 KV Cache 压缩进低维潜在空间 | [Python 多头潜在注意力 MLA](<../Python/Modern AI/MLA_GUIDE.md>) |
| 推理模型如何去掉 Critic 网络做组内相对强化学习 | [Python 组相对策略优化 GRPO](<../Python/Modern AI/GRPO_GUIDE.md>) |
| 回归结果如何增加预测区间 | [Python 保形预测](<../Python/Neural Network/UNCERTAINTY_GUIDE.md>) |
| 速度场如何把噪声转成目标分布 | [Matlab Flow Matching](<../Matlab/Modern Computing/FLOW_MATCHING_GUIDE.md>) |
| 已知区间平均速度时如何一步到达目标 | [Matlab MeanFlow 采样](<../Matlab/Modern Computing/MEAN_FLOW_SAMPLING_GUIDE.md>) |
| 如何从带噪轨迹找出方程的主要项 | [Matlab 弱形式 SINDy](<../Matlab/Modern Computing/WEAK_SINDY_GUIDE.md>) |
| 怎样单独控制旧内容擦除和新值写入 | [Python Gated DeltaNet-2](<../Python/Modern AI/DELTA_MEMORY_GUIDE.md>) |
| 搜索结果为什么会因一个词改变排名 | [Python 多向量检索](<../Python/Modern AI/LATE_INTERACTION_GUIDE.md>) |
| 预测区间覆盖了所有天数，为什么还会扣分 | [Python 分位数预测评分](<../Python/Data Analysis/QUANTILE_FORECAST_GUIDE.md>) |
| 每路都取加权平均，为什么总和还会变 | [Python mHC 残差混合](<../Python/Neural Network/SINKHORN_RESIDUAL_GUIDE.md>) |
| 能用几十个色斑表示一幅图吗 | [Matlab 二维高斯拟合](<../Matlab/Modern Computing/GAUSSIAN_IMAGE_GUIDE.md>) |
| 多个目标的结果还不确定时如何挑选下一次实验 | [Python 期望超体积改进](<../Python/Multi-Objective Optimization/EHVI_GUIDE.md>) |
| 如何给矩阵权重和偏置选不同的优化器 | [Python Muon 实验](<../Python/Neural Network/MUON_OPTIMIZER_GUIDE.md>) |
| 如何确认手写梯度是否正确 | [Mathematica 梯度检查](../Mathematica/Examples/GRADIENT_CHECK_GUIDE.md) |

## 学习策略

- 先读入口导读，再进细节教程。
- 先跑通最小示例，再改参数。
- 先记录报错，再尝试修复。
- 不同工具之间做对照学习，例如 Python 和 Matlab 的矩阵、Matlab 和 Mathematica 的绘图。

## 下一步

如果你不知道从哪里开始，先按 [30 天学习计划](30_DAY_PLAN.md) 走一遍。走完后，再根据自己的目标选择深入方向。
