# Learn

一个面向新手的学习资料库，用来整理 GitHub、Linux、Markdown、Python、HTML、Matlab、Mathematica 等教程、脚本示例和实践笔记。

这个仓库里的内容一部分来自开源项目和公开资料，一部分是结合 AI 重新整理后的学习笔记。你可以把它当成个人知识库，也可以按目录直接查找需要的教程、命令和示例代码。

## 快速开始

如果你是第一次打开这个仓库，建议按下面顺序阅读：

| 顺序 | 入口 | 你会学到什么 |
| :--- | :--- | :--- |
| 1 | [知识地图总览](docs/KNOWLEDGE_MAP.md) | 了解各目录之间的关系 |
| 2 | [30 天学习计划](docs/30_DAY_PLAN.md) | 按天安排学习主题和小产出 |
| 3 | [内容阅读指南](docs/READING_GUIDE.md) | 按目标选择应该先读哪些目录 |
| 4 | [新手学习路线](docs/LEARNING_PATH.md) | 了解整个仓库的学习顺序 |
| 5 | [Markdown 学习导读](Markdown/LEARNING_GUIDE.md) | 学会写 README、笔记和教程 |
| 6 | [GitHub 学习导读](Github/LEARNING_GUIDE.md) | 学会提交、推送和团队协作 |
| 7 | [Linux 学习导读](Linux/LEARNING_GUIDE.md) | 学会命令行、服务器和 SSH 基础 |
| 8 | [Python 学习导读](Python/LEARNING_GUIDE.md) | 开始写自己的自动化脚本 |
| 9 | [HTML 基础教程](HTML/Basics/README.md) | 学会修改静态网页示例 |
| 10 | [新手常见问题排查手册](docs/TROUBLESHOOTING.md) | 遇到报错时知道先查哪里 |
| 11 | [学习记录模板](docs/STUDY_NOTES_TEMPLATE.md) | 把学习、报错和解决过程记录下来 |

如果你只是想查资料，可以直接从下面的专题导航进入。

## 专题导航

| 专题 | 入口 | 适合人群 | 重点内容 |
| :--- | :--- | :--- | :--- |
| GitHub | [Github](Github/README.md) | 不熟悉 Git 和 GitHub 的新手 | Git 基础、提交推送、分支、PR、Actions 自动检查 |
| Linux | [Linux](Linux/README.md) | 想学习命令行、VPS、SSH 的用户 | 文件操作、权限、服务排查与加固、网络、SSH 安全 |
| Markdown | [Markdown](Markdown/README.md) | 想写文档、博客、README 的用户 | 标题、列表、表格、代码块、Mermaid、模板 |
| Python | [Python](Python/README.md) | 想入门编程、自动化脚本和算法示例的用户 | 基础语法、脚本、神经网络、现代 AI、多目标优化 |
| HTML | [HTML](HTML/README.md) | 想修改网页示例的用户 | HTML、CSS、JavaScript、静态页面和现代 Web API |
| Matlab | [Matlab](Matlab/README.md) | 做工程计算、优化算法、神经网络的用户 | 基础教程、现代计算、多目标优化、神经网络 |
| Mathematica | [Mathematica](Mathematica/README.md) | 做符号计算和数学可视化的用户 | Wolfram Language 基础、符号计算、图与机器学习案例 |

## 推荐入口

### 学习路线

- [知识地图总览](docs/KNOWLEDGE_MAP.md)
- [30 天学习计划](docs/30_DAY_PLAN.md)
- [内容阅读指南](docs/READING_GUIDE.md)
- [后续深入路线](docs/NEXT_STEP_ROUTES.md)
- [新手检查清单合集](docs/CHECKLISTS.md)
- [Learn 新手学习路线](docs/LEARNING_PATH.md)
- [新手术语表](docs/GLOSSARY.md)
- [新手练习题与自查答案](docs/PRACTICE_EXERCISES.md)
- [新手常见问题排查手册](docs/TROUBLESHOOTING.md)
- [学习记录模板](docs/STUDY_NOTES_TEMPLATE.md)
- [文档整理规范](docs/STYLE_GUIDE.md)
- [示例代码规范](docs/CODE_STYLE.md)

### 常用教程

- [Python 3.15 新特性与迁移](Python/Modern%20Python/PYTHON_315_MIGRATION_GUIDE.md)：编码、哨兵值、导入变化与回退流程
- [Agent 评测入门](Python/Modern%20AI/AGENT_EVALUATION_GUIDE.md)：答案与过程分别计分、固定用例和离线评测
- [DuckDB 数据分析入门](Python/Data%20Analysis/README.md)：CSV、SQL 汇总、参数绑定与临时 Parquet 往返
- [Polars 惰性查询](<Python/Data Analysis/POLARS_LAZY_QUERY_GUIDE.md>)：用查询计划观察过滤下推和列裁剪
- [销量预测评分](<Python/Data Analysis/QUANTILE_FORECAST_GUIDE.md>)：看懂覆盖率相同的两个预测为什么得分不同

- [MCP 工具协议与安全边界](Python/Modern%20AI/MCP_TOOLS_GUIDE.md)：工具发现、调用消息与离线练习
- [混合检索与 RRF 排名融合](Python/Modern%20AI/HYBRID_RETRIEVAL_GUIDE.md)：多路排名、权重与检索评估
- [CSS @scope 组件样式边界](HTML/Examples/scoped-css/README.md)：作用域、下界与基础回退

- [当前代码教程精选与阅读路线](docs/CURRENT_CODE_TUTORIALS.md)：官方来源、核验日期、版本边界与本地案例
- [uv 项目工作流](Python/UV_WORKFLOW_GUIDE.md)：依赖锁定、同步环境与运行测试
- [Python 结构化并发](Python/Modern%20Python/README.md)：TaskGroup、超时、取消与离线测试
- [可靠 Fetch 请求案例](HTML/Examples/reliable-fetch/README.md)：HTTP 错误、取消和旧响应竞态

- [GitHub 学习导读](Github/LEARNING_GUIDE.md)
- [GitHub 常见问题](Github/FAQ.md)
- [GitHub 真实场景指南](Github/SCENARIOS.md)
- [Pull Request Review 入门指南](Github/REVIEW_GUIDE.md)
- [GitHub 账号安全：2FA、Passkey 与恢复方案](Github/docs/part1-basics/1.4-account-security.md)
- [GitHub Actions 自动检查教程](Github/docs/part5-advanced-tools/5.2-github-actions-ci.md)
- [构建证明、OIDC 与不可变发布](Github/docs/part5-advanced-tools/5.3-secure-releases.md)
- [GitHub 可复用工作流与 Dependabot 分组升级](Github/docs/part5-advanced-tools/5.4-reusable-workflows.md)
- [GitHub CLI 终端自动化](Github/docs/part5-advanced-tools/5.5-github-cli.md)
- [Linux 学习导读](Linux/LEARNING_GUIDE.md)
- [Linux 常见问题](Linux/FAQ.md)
- [Linux VPS 日常运维导读](Linux/OPERATIONS_GUIDE.md)
- [Linux VPS 基础安全清单](Linux/SECURITY_BASELINE.md)
- [Linux 现代终端效率工具](Linux/docs/part1-basics/1.5-modern-cli-tools.md)
- [Docker 容器极简入门](Linux/docs/part4-vps-tools/4.3-docker-basics.md)
- [eBPF 内核观测入门](Linux/docs/part2-system-admin/2.5-ebpf-intro.md)
- [systemd Timers 替代传统 Cron 定时任务](Linux/docs/part2-system-admin/2.6-systemd-timers.md)
- [UFW 防火墙与自动安全更新](Linux/docs/part3-network-ssh/3.3-firewall-updates.md)
- [systemd 服务沙箱与凭据管理](Linux/docs/part2-system-admin/2.4-systemd-hardening.md)
- [Markdown 学习导读](Markdown/LEARNING_GUIDE.md)
- [Markdown 常见问题](Markdown/FAQ.md)
- [Markdown 写作进阶指南](Markdown/WRITING_GUIDE.md)
- [README 审查清单](Markdown/README_REVIEW_CHECKLIST.md)
- [Python 学习与自动化脚本](Python/README.md)
- [Python 学习导读](Python/LEARNING_GUIDE.md)
- [Python 常见问题](Python/FAQ.md)
- [Python 小项目学习路线](Python/PROJECT_ROADMAP.md)
- [Python 环境与依赖管理指南](Python/ENVIRONMENT_GUIDE.md)
- [Python 现代项目结构与 `pyproject.toml` 入门](Python/MODERN_PROJECT_GUIDE.md)
- [Python 优秀开源仓库导读](Python/EXTERNAL_REPOSITORIES.md)
- [HTML 基础教程](HTML/Basics/README.md)
- [网页无障碍基础](HTML/Basics/1.9-accessibility-basics.md)
- [HTML 静态网页案例集合](HTML/Examples/README.md)
- [现代 Web API 实验台](HTML/Examples/modern-web-apis/README.md)
- [现代 CSS 新特性实验台](HTML/Examples/modern-css-features/README.md)
- [现代 JavaScript ES2024-2026 新特性](HTML/Examples/es2024-2026-features/README.md)
- [WebGPU 初学导引](HTML/Examples/webgpu-basics/README.md)
- [JavaScript Temporal API 实验台](HTML/Examples/temporal-api/README.md)
- [原生互斥手风琴与 oklch/color-mix 实验台](HTML/Examples/native-accordion-color/README.md)
- [原生 UI 2026 实验台](HTML/Examples/native-ui-2026/README.md)
- [HTML 优秀网页项目导读](HTML/EXTERNAL_REPOSITORIES.md)

### 计算与建模

- [Matlab 学习与算法资料库](Matlab/README.md)
- [Matlab 学习导读](Matlab/LEARNING_GUIDE.md)
- [Matlab 常见问题](Matlab/FAQ.md)
- [Matlab 案例阅读指南](Matlab/CASE_READING_GUIDE.md)
- [Matlab 数据与绘图入门指南](Matlab/DATA_PLOT_GUIDE.md)
- [Matlab 深度学习现代工作流与旧案例迁移](<Matlab/Neural Network/MODERN_WORKFLOW_GUIDE.md>)
- [Matlab 现代计算案例](<Matlab/Modern Computing/README.md>)
- [Simulink RC 滤波电路仿真](<Matlab/Modern Computing/SIMULINK_RC_CIRCUIT_GUIDE.md>)
- [MATLAB Coder 入门：从 M 代码到 C/C++ 源码](<Matlab/Modern Computing/MATLAB_CODER_GUIDE.md>)
- [MATLAB 与 PyTorch / ONNX 模型互通](<Matlab/Modern Computing/MATLAB_ONNX_INTEROP_GUIDE.md>)
- [Matlab 示例运行指南](Matlab/RUNNING_EXAMPLES.md)
- [Matlab 示例运行索引](Matlab/EXAMPLE_RUN_INDEX.md)
- [Mathematica 学习笔记](Mathematica/README.md)
- [Mathematica 学习导读](Mathematica/LEARNING_GUIDE.md)
- [Mathematica 常见问题](Mathematica/FAQ.md)
- [Mathematica 专题学习指南](Mathematica/TOPIC_GUIDE.md)
- [Mathematica Notebook 写作指南](Mathematica/NOTEBOOK_GUIDE.md)
- [Mathematica 可运行案例](Mathematica/Examples/README.md)

### 脚本与模板

- [GitHub 构建证明工作流模板](Github/examples/attested-release.yml)
- [Python 自动化脚本索引](Python/Auto_scripts/README.md)
- [Python 自动化脚本依赖总览](Python/Auto_scripts/DEPENDENCIES.md)
- [Python 自动化脚本统一运行与安全说明](Python/Auto_scripts/STANDARDIZED_USAGE.md)
- [Python 神经网络示例](<Python/Neural Network/README.md>)
- [Python 神经网络模型选择指南](<Python/Neural Network/MODEL_SELECTION.md>)
- [Python 现代 AI 原理案例](<Python/Modern AI/README.md>)
- [Python 多目标优化示例](<Python/Multi-Objective Optimization/README.md>)
- [Python 多目标优化算法索引](<Python/Multi-Objective Optimization/ALGORITHM_INDEX.md>)
- [Markdown 示例与模板](Markdown/examples/README.md)
- [README 模板](Markdown/examples/readme-template.md)
- [仓库审查报告与验证边界](docs/REPOSITORY_AUDIT.md)
- [文档维护者指南](.github/scripts/MAINTAINER_GUIDE.md)
- [代码与文档检查脚本](.github/scripts/README.md)
- [参与贡献](CONTRIBUTING.md)

## 目录概览

```text
Learn/
├── .github/         GitHub Actions、PR 模板与代码/文档检查脚本
├── Github/          GitHub 新手教程
├── Linux/           Linux 与 VPS 实用手册
├── Markdown/        Markdown 语法教程和写作模板
├── Python/          Python 基础教程和自动化脚本
├── HTML/            HTML/CSS/JavaScript 基础和网页示例
├── Matlab/          Matlab 基础、优化算法、神经网络案例
├── Mathematica/     Mathematica / Wolfram Language 教程
└── docs/            仓库级学习路线、练习题和文档规范
```

## 各目录说明

### GitHub

[Github](Github/README.md) 是一套面向新手的 GitHub 教程，覆盖：

- [GitHub 学习导读](Github/LEARNING_GUIDE.md)
- [GitHub 常见问题](Github/FAQ.md)
- [GitHub 真实场景指南](Github/SCENARIOS.md)
- [Pull Request Review 入门指南](Github/REVIEW_GUIDE.md)
- [GitHub 账号安全](Github/docs/part1-basics/1.4-account-security.md)
- Git 与 GitHub 的区别
- Git 安装、账号配置、SSH 密钥
- 工作区、暂存区、本地仓库、远程仓库
- 常用 Git 命令
- 本地项目上传到 GitHub
- VS Code 图形化 Git 工作流
- 分支、Pull Request、冲突解决
- `.gitignore`、Commit 规范、Issue 写法
- GitHub 脚本短链和 Cloudflare Workers 实用技巧
- GitHub Actions 自动代码检查与安全基础
- 2FA、Passkey、恢复码与凭据安全
- Artifact Attestations、OIDC 与不可变发布

### Linux

[Linux](Linux/README.md) 已整理成“基础教程 + 系统管理 + SSH 安全 + VPS 工具”的结构，适合从零理解命令行和服务器操作。

重点内容：

- [Linux 学习导读](Linux/LEARNING_GUIDE.md)
- [Linux 常见问题](Linux/FAQ.md)
- [Linux VPS 日常运维导读](Linux/OPERATIONS_GUIDE.md)
- [Linux VPS 基础安全清单](Linux/SECURITY_BASELINE.md)
- [UFW 防火墙与自动安全更新](Linux/docs/part3-network-ssh/3.3-firewall-updates.md)
- [systemd 服务沙箱与凭据管理](Linux/docs/part2-system-admin/2.4-systemd-hardening.md)
- Linux 入门概念
- 文件和目录操作
- 文件查看、编辑、搜索
- 权限与所有者
- 进程、服务、系统资源
- 软件包管理
- 网络工具与 SSH 登录
- SSH 安全加固和日志排查
- VPS 常用脚本速查表
- UFW 规则、日志和自动安全更新检查
- systemd 服务沙箱、动态用户和凭据管理

### Markdown

[Markdown](Markdown/README.md) 是一份完整的 Markdown 语法教程，适合写 GitHub README、博客、教程和学习笔记。

重点内容：

- [Markdown 学习导读](Markdown/LEARNING_GUIDE.md)
- [Markdown 常见问题](Markdown/FAQ.md)
- [Markdown 写作进阶指南](Markdown/WRITING_GUIDE.md)
- [README 审查清单](Markdown/README_REVIEW_CHECKLIST.md)
- 标题、段落、换行
- 加粗、斜体、删除线
- 引用、列表、任务列表
- 链接、图片
- 行内代码、代码块
- 表格、分割线、脚注
- 数学公式和 Mermaid 图表
- CSDN、Hexo / 安知鱼主题扩展语法说明

### Python

[Python](Python/README.md) 目录包含 Python 基础教程和脚本示例：

- [学习导读](Python/LEARNING_GUIDE.md)：小项目路线、虚拟环境、命令行参数、文件处理、数据处理和爬虫安全边界
- [常见问题](Python/FAQ.md)：解释器、依赖、虚拟环境、路径、爬虫和批量文件处理
- [小项目学习路线](Python/PROJECT_ROADMAP.md)：按脚本能力逐步学习输入输出、文件整理、数据处理、网络请求和命令行工具
- [环境与依赖管理指南](Python/ENVIRONMENT_GUIDE.md)：解释 Python 版本、虚拟环境、pip、依赖列表和 VS Code 解释器
- [现代项目结构与 `pyproject.toml`](Python/MODERN_PROJECT_GUIDE.md)：说明 `src` 布局、可编辑安装和依赖组
- [优秀开源仓库导读](Python/EXTERNAL_REPOSITORIES.md)：适合初学者继续学习的 Python 外部资源
- [Basics](Python/Basics/README.md)：Python 基础教程，适合新手入门
- [Auto_scripts](Python/Auto_scripts/README.md)：日常自动化脚本集合
- [Neural Network](<Python/Neural Network/README.md>)：神经网络入门示例
- [Modern AI](<Python/Modern AI/README.md>)：注意力、RoPE、分块 Softmax、GQA、KV Cache、推测解码、分页缓存、INT4 量化、RAG、LoRA 和稀疏 MoE 原理示例
- [RoPE 与分块注意力教程](<Python/Modern AI/ATTENTION_MECHANICS_GUIDE.md>)：位置旋转、在线累积与计算结果验证
- [保形预测教程](<Python/Neural Network/UNCERTAINTY_GUIDE.md>)：回归预测区间、独立校准与覆盖条件
- [Muon 优化器教程](<Python/Neural Network/MUON_OPTIMIZER_GUIDE.md>)：用小网络比较矩阵优化器与 AdamW
- [mHC 残差混合](<Python/Neural Network/SINKHORN_RESIDUAL_GUIDE.md>)：追踪三路信号经过十层后的总和
- [Multi-Objective Optimization](<Python/Multi-Objective Optimization/README.md>)：多目标优化入门示例
- [期望超体积改进](<Python/Multi-Objective Optimization/EHVI_GUIDE.md>)：用预测结果的面积增量排序候选
- [Gated DeltaNet-2 状态更新](<Python/Modern AI/DELTA_MEMORY_GUIDE.md>)：对照衰减、擦除和写入
- [多向量检索](<Python/Modern AI/LATE_INTERACTION_GUIDE.md>)：手算 MaxSim，观察逐词打分怎样改变排名
- [Grab](Python/Grab/README.md)：图片抓取示例
- [Love](Python/Love/README.md)：Python 图形小程序示例

自动化脚本涉及文件整理、网站检测、批量重命名、PDF 文本提取、Excel 处理、图片处理、邮件发送等场景。运行前建议先看 [依赖总览](Python/Auto_scripts/DEPENDENCIES.md) 和 [统一运行与安全说明](Python/Auto_scripts/STANDARDIZED_USAGE.md)。

### HTML

[HTML](HTML/README.md) 目录保存网页基础教程和静态页面示例：

- [Basics](HTML/Basics/README.md)：HTML、CSS、JavaScript 基础教程
- [网页无障碍基础](HTML/Basics/1.9-accessibility-basics.md)：语义 HTML、表单标签、键盘操作和焦点检查
- [Examples](HTML/Examples/README.md)：静态页面、数据面板、交互组件和现代 Web API 案例
- [原生 UI 2026](HTML/Examples/native-ui-2026/README.md)：声明式命令、锚点定位和滚动驱动动画
- [优秀外部项目导读](HTML/EXTERNAL_REPOSITORIES.md)：适合初学者继续练习的网页项目和模板资源
- [Birthday](HTML/Birthday/README.md)：生日快乐网页
- [Love](HTML/Love/README.md)：表白网页示例

更多表白网页示例可参考 [Awesome-Love-Code](https://github.com/sun0225SUN/Awesome-Love-Code)。

### Matlab

[Matlab](Matlab/README.md) 目录包含 Matlab 学习资料和算法代码：

- [学习导读](Matlab/LEARNING_GUIDE.md)：Matlab 学习路线、数据导入导出、绘图、案例阅读顺序和跨工具对照
- [常见问题](Matlab/FAQ.md)：路径、矩阵维度、工具箱、随机结果和绘图解释
- [案例阅读指南](Matlab/CASE_READING_GUIDE.md)：如何拆解 Matlab 算法和模型案例的入口、数据、参数和输出
- [数据与绘图入门指南](Matlab/DATA_PLOT_GUIDE.md)：数据导入、表格/矩阵选择、绘图结构和结果解释
- [Basics](Matlab/Basics/README.md)：Matlab 基础命令、矩阵、绘图、脚本、函数和并行计算
- [Modern Computing](<Matlab/Modern Computing/README.md>)：自注意力、物理约束损失、Fourier Neural Operator 与 Flow Matching 原理案例
- [Flow Matching 教程](<Matlab/Modern Computing/FLOW_MATCHING_GUIDE.md>)：从条件路径和速度回归到 ODE 生成
- [MeanFlow 单步采样教程](<Matlab/Modern Computing/MEAN_FLOW_SAMPLING_GUIDE.md>)：区间平均速度、Euler 积分与误差对照
- [弱形式 SINDy 教程](<Matlab/Modern Computing/WEAK_SINDY_GUIDE.md>)：从带噪轨迹识别稀疏微分方程
- [二维高斯图像拟合](<Matlab/Modern Computing/GAUSSIAN_IMAGE_GUIDE.md>)：比较 36 和 256 个高斯重建的日落
- [Multi-Objective Optimization](<Matlab/Multi-Objective Optimization/README.md>)：多目标优化算法示例
- [Neural Network](<Matlab/Neural Network/README.md>)：分类、回归、时间序列预测等神经网络案例
- [深度学习现代工作流与旧案例迁移](<Matlab/Neural Network/MODERN_WORKFLOW_GUIDE.md>)：说明 `trainnet`、`dlnetwork` 与历史接口的版本边界
- [示例运行指南](Matlab/RUNNING_EXAMPLES.md)：运行 Matlab 案例前的路径、数据、工具箱和报错排查
- [示例运行索引](Matlab/EXAMPLE_RUN_INDEX.md)：快速查找算法和模型入口

其中 Matlab 基础内容参考了郭彦甫老师的 MATLAB 课程，并结合 AI 整理。

### Mathematica

[Mathematica](Mathematica/README.md) 记录 Mathematica / Wolfram Language 基础教程、命令速查和可运行脚本，适合做符号计算、公式推导、矩阵运算和数学可视化。建议先看 [Mathematica 学习导读](Mathematica/LEARNING_GUIDE.md)，再进入 [基础教程](Mathematica/Basics/README.md) 和 [可运行案例](Mathematica/Examples/README.md)。

[梯度推导与检查教程](Mathematica/Examples/GRADIENT_CHECK_GUIDE.md) 使用小网络连接符号计算、数值差分与梯度下降。

## 文档维护

提交前运行统一检查入口：

```powershell
powershell -ExecutionPolicy Bypass -File .\.github\scripts\check-all.ps1
```

GitHub Actions 会在推送和 Pull Request 中运行同一套检查。

相关维护文档：

- [文档整理规范](docs/STYLE_GUIDE.md)
- [示例代码规范](docs/CODE_STYLE.md)
- [文档维护者指南](.github/scripts/MAINTAINER_GUIDE.md)
- [代码与文档检查脚本说明](.github/scripts/README.md)
- [参与贡献](CONTRIBUTING.md)
- [更新日志](CHANGELOG.md)

## 使用提醒

本仓库内容主要用于学习和记录。涉及一键脚本、VPS 操作、SSH 配置、远程安装命令、爬虫、批量文件处理、邮件发送、API Token 或密码时，请先阅读脚本内容，确认来源和风险，并在重要环境中做好备份。
