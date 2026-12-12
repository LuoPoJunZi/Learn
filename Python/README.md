# Python 学习与自动化脚本

这个目录整理 Python 基础教程、自动化脚本、算法示例、图片抓取示例和趣味小程序。

## 目录说明

### 学习导读

[Python 学习导读](LEARNING_GUIDE.md) 串起小项目路线、虚拟环境、命令行参数、文件处理、数据处理、爬虫安全边界和脚本打包思路。

[Python 常见问题](FAQ.md) 汇总解释器、依赖安装、虚拟环境、相对路径、双击运行、数据结构、爬虫和批量文件处理常见疑问。

[Python 小项目学习路线](PROJECT_ROADMAP.md) 按输入输出、文本处理、文件整理、表格处理、图片/PDF、网络请求、命令行工具和算法示例安排学习顺序。

[Python 环境与依赖管理指南](ENVIRONMENT_GUIDE.md) 专门说明当前 Python 解释器路径、虚拟环境、`pip`、`requirements.txt` 和 VS Code 解释器选择。

[Python 现代项目结构与 `pyproject.toml` 入门](MODERN_PROJECT_GUIDE.md) 说明什么时候从单文件升级到项目、如何使用 `src` 布局、可编辑安装和依赖组。

### 现代开发实践

- [Python 3.15 新特性与迁移](Modern%20Python/PYTHON_315_MIGRATION_GUIDE.md)：先检查解释器与编码，再在独立环境验证新特性，不覆盖旧环境。
- [DuckDB 数据分析入门](Data%20Analysis/README.md)：读取固定 CSV、执行分组汇总与参数化筛选，附可选 Parquet 临时文件验证。
- [Polars 惰性查询](<Data Analysis/POLARS_LAZY_QUERY_GUIDE.md>)：用同一份 CSV 查看过滤下推和列裁剪。
- [销量预测打分](<Data Analysis/QUANTILE_FORECAST_GUIDE.md>)：对比中位数误差、覆盖率和 WQL。
- [Agent 评测入门](Modern%20AI/AGENT_EVALUATION_GUIDE.md)：纯标准库离线评测台，区分答案准确率、严格任务成功率和工具错误率。

- [uv 项目工作流](UV_WORKFLOW_GUIDE.md)：从依赖声明、锁文件到环境同步与测试，在独立练习目录操作。
- [Modern Python：结构化并发](Modern%20Python/README.md)：Python 3.11+ 标准库演示 TaskGroup、超时和取消，附六项离线测试。
- [当前代码教程精选](../docs/CURRENT_CODE_TUTORIALS.md)：官方来源、核验日期与 Python 3.14 特性导读；明确区分版本新增与成熟实践。

### 外部资源导读

[优秀开源仓库导读](EXTERNAL_REPOSITORIES.md) 介绍了几个适合初学者继续学习的 Python 仓库：

- [walter201230/Python](https://github.com/walter201230/Python)：小白 Python 教程
- [TheAlgorithms/Python](https://github.com/TheAlgorithms/Python)：算法和数据结构实现
- [geekcomputers/Python](https://github.com/geekcomputers/Python)：实用脚本和自动化示例

### Basics

[Basics](Basics/README.md) 是写给新手的 Python 基础教程，包含：

- 安装、运行与编辑器
- 变量、注释、输入输出
- 常用数据类型
- 条件判断与循环
- 函数与模块
- 文件读写与异常处理
- 虚拟环境与第三方库
- 新手练习路线

如果你还不熟悉 Python 语法，建议先从这里开始。

### Auto_scripts

[Auto_scripts](Auto_scripts/README.md) 是日常自动化脚本集合，包含文件整理、网站检测、图片处理、PDF/Excel 处理、邮件发送等工具。

推荐先看 [Auto_scripts 脚本索引](Auto_scripts/README.md)，按用途选择脚本。

真正运行批量操作或账号脚本前，再读 [统一运行与安全说明](Auto_scripts/STANDARDIZED_USAGE.md)，了解预演模式、环境变量和标准化后的默认行为。

### Neural Network

[Neural Network](<Neural Network/README.md>) 保存 Python 神经网络入门示例。

当前示例：

- 线性回归梯度下降
- 感知机二分类
- 逻辑回归二分类
- 简单 MLP 学习 XOR
- [mHC 残差混合](<Neural Network/SINKHORN_RESIDUAL_GUIDE.md>)：手算加权平均，再观察十层混合后的总和。

这些示例优先使用 Python 标准库，适合先理解原理，再继续学习 NumPy、scikit-learn 或 PyTorch。

[保形预测教程与代码](<Neural Network/UNCERTAINTY_GUIDE.md>) 补充回归结果的区间校准、有限样本分位数和分布漂移的影响。

[Muon 优化器教程与代码](<Neural Network/MUON_OPTIMIZER_GUIDE.md>) 使用 PyTorch CPU 演示如何给矩阵权重与偏置分配优化器。

### Modern AI

[Modern AI](<Modern AI/README.md>) 用纯 Python 标准库拆解现代生成式 AI 的基础原理。

当前示例：

- 缩放点积注意力与因果遮罩
- [多向量检索](<Modern AI/LATE_INTERACTION_GUIDE.md>)：对比 MaxSim 与逐词前两名平均。
- 分组查询注意力 GQA 与 KV 头共享
- KV Cache 自回归解码与重复计算对比
- 贪心推测解码与目标模型成批验证
- 分页 KV Cache 的块分配、回收与复用
- INT4 分组权重量化、误差与存储估算
- 迷你 BPE Tokenizer
- 基于 TF-IDF 的迷你 RAG 检索流程
- LoRA 低秩权重更新
- 稀疏 MoE Top-k 专家路由
- RoPE 旋转位置编码与相对位置恒等式
- 在线 Softmax 分块注意力与精确结果对照

[MCP 工具协议教程](Modern%20AI/MCP_TOOLS_GUIDE.md) 补充工具消息与安全边界；[混合检索与 RRF](Modern%20AI/HYBRID_RETRIEVAL_GUIDE.md) 补充多路排名融合与最小检索评估，均提供标准库离线案例。

[RoPE 与分块注意力教程](<Modern AI/ATTENTION_MECHANICS_GUIDE.md>) 将两个新案例接入注意力、GQA 和 KV Cache 学习路线。

这些案例不会下载模型或调用在线 API，适合在进入 PyTorch、Transformers、推理引擎和向量数据库之前建立计算直觉。

### Multi-Objective Optimization

[Multi-Objective Optimization](<Multi-Objective Optimization/README.md>) 保存 Python 多目标优化入门示例。

当前示例：

- 加权和网格搜索
- 简化 Pareto 前沿筛选
- 迷你 NSGA-II
- 简化 MOEA/D

这些示例适合和 Matlab 多目标优化目录对照学习。

### Grab

[Grab](Grab/README.md) 保存图片抓取相关脚本。

当前入口：

- [图片抓取示例说明](Grab/README.md)
- [Grabpicture.py](Grab/Grabpicture.py)

运行前建议先检查目标网站规则、请求频率和保存路径。

### Love

[Love](Love/README.md) 保存 Python 表白小程序示例。

这些示例更偏趣味和学习用途，适合练习图形界面、动画或基础脚本结构。

## 运行环境

建议使用 Python 3.10 或更新版本。

常见依赖可能包括：

- `requests`
- `pandas`
- `openpyxl`
- `Pillow`
- `PyPDF2` 或其他 PDF 处理库
- `tweepy`

算法入门示例目前优先使用标准库。具体依赖以每个脚本目录下的 README 和代码 import 为准。

## 运行脚本前

1. 进入对应脚本目录。
2. 阅读该目录下的 `README.md`。
3. 检查脚本顶部的 import，确认依赖已安装。
4. 检查输入路径、输出路径、账号凭证等配置。
5. 涉及网络请求、邮件、社交平台 API 时，不要把 Token、密码写入仓库。

## 安全提醒

- 爬取网站前先确认目标站点是否允许访问。
- 下载图片或文件时注意版权和来源。
- 邮件脚本不要直接写真实邮箱密码，优先使用环境变量或应用专用密码。
- Twitter/X API、SMTP 密码等敏感信息不要提交到 GitHub。
- 批量删除、移动、重命名文件前，先在测试目录运行。
