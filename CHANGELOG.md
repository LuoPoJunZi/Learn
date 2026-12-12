# 更新日志

这个文件记录仓库中比较重要的文档结构调整，方便以后回看每一轮优化做了什么。

## 2026-12-12

- 新增三个纯标准库 Python 示例及回归测试：[多向量检索](<Python/Modern AI/LATE_INTERACTION_GUIDE.md>)、[分位数预测评分](<Python/Data Analysis/QUANTILE_FORECAST_GUIDE.md>)和 [mHC 残差混合](<Python/Neural Network/SINKHORN_RESIDUAL_GUIDE.md>)。
- 新增 [Matlab 二维高斯图像拟合](<Matlab/Modern Computing/GAUSSIAN_IMAGE_GUIDE.md>)，用合成日落图比较两种网格密度下的重建效果。

## 2026-12-11

- 新增 [PyTorch Muon 优化器案例](<Python/Neural Network/MUON_OPTIMIZER_GUIDE.md>)，以相同初始权重比较 AdamW 与 Muon 混合训练。
- 新增 [Polars 惰性查询案例](<Python/Data Analysis/POLARS_LAZY_QUERY_GUIDE.md>)，复用订单 CSV 展示筛选下推、列裁剪和结果核对。
- 新增 [Matlab MeanFlow 单步采样案例](<Matlab/Modern Computing/MEAN_FLOW_SAMPLING_GUIDE.md>)，比较解析平均速度与 Euler 积分，并以中心差分校验恒等式。
- 新增 [Gated DeltaNet-2 状态更新](<Python/Modern AI/DELTA_MEMORY_GUIDE.md>)，比较独立擦除与写入的效果。
- 新增 [期望超体积改进](<Python/Multi-Objective Optimization/EHVI_GUIDE.md>)，计算结果不确定时的候选面积增量。
- 新增 [Matlab 弱形式 SINDy](<Matlab/Modern Computing/WEAK_SINDY_GUIDE.md>)，从带噪观测识别动力学并用新初值验证。

## 2026-11-20

### 目录与代码规范化

- **Linux 目录与编号规范**：合并重复目录 `Linux/docs/part4-tools/` 至 `Linux/docs/part4-vps-tools/4.3-docker-basics.md`，消除两个 `4.1` 编号冲突；将 `Linux/docs/part1-basics/1.6-modern-cli-tools.md` 顺延规范为 `1.5-modern-cli-tools.md` 并补齐遗漏的三级标题，在 [旧内容迁移索引](Linux/docs/appendix/original-content-map.md) 中记录路径映射。
- **HTML/Examples 结构统一**：将 `modern-css-features`、`es2024-2026-features`、`webgpu-basics` 三个单文件页面拆分为与其他案例一致的 `index.html` + `style.css`（+ `script.js`）分离结构，并将内联 `onclick` 改为事件监听器绑定。
- **Matlab 指南命名统一**：将 `Matlab/Modern Computing/` 下三篇指南统一规范为全大写 `SIMULINK_RC_CIRCUIT_GUIDE.md`、`MATLAB_CODER_GUIDE.md`、`MATLAB_ONNX_INTEROP_GUIDE.md`，并在对应 README 中保留旧文件名映射表。
- **维护脚本收归 `.github/scripts/`**：将根目录非教程维护目录 `scripts/` 迁移至 [.github/scripts/](.github/scripts/README.md)，让根目录仅保留学习专题与 `docs/`，同时保持 GitHub Actions 与全部离线回归测试正常执行。
- **维护索引同步**：在 [.github/scripts/README.md](.github/scripts/README.md) 登记 `test_frontier_ai_2026.py`，并更新 [知识地图](docs/KNOWLEDGE_MAP.md) 与根目录导航。

### 新增前沿教程

- 新增 [多头潜在注意力 MLA](<Python/Modern AI/MLA_GUIDE.md>)、[组相对策略优化 GRPO](<Python/Modern AI/GRPO_GUIDE.md>) 与 [A2A 多智能体协议](<Python/Modern AI/A2A_PROTOCOL_GUIDE.md>) 教程、标准库实现及 8 项离线回归测试。
- 新增 [JavaScript Temporal API 实验台](HTML/Examples/temporal-api/README.md)、[原生互斥手风琴与 oklch/color-mix 实验台](HTML/Examples/native-accordion-color/README.md) 与 [systemd Timers 教程](Linux/docs/part2-system-admin/2.6-systemd-timers.md)。

## 2026-11-10

### 仓库审查与修复

- 修复 NSGA-II 拥挤距离的空前沿和常量目标除零边界，同步原讲解代码并新增 MATLAB 测试；本机批处理超时，未宣称已运行通过。

- 修复批量重命名的分隔符输入、分类脚本的链接目标保护和空目录预演遗漏父目录；只在临时目录中回归验证。
- 加固 Agent 评测实际字段类型校验，避免字符串 `"false"` 被误计为成功。
- 扩展 JavaScript 检查到 HTML 内嵌脚本及 `.cjs/.mjs`，增加 HTML 本地资源检查、目录级大小写冲突检测和 `.venv*` 环境排除。
- 补齐三个 Matlab 神经网络入口、历史多目标算法使用说明与网页 README 导航，保留原文件及在线入口。
- 新增 14 项安全回归测试，CI 配置扩展为 Ubuntu/Windows 矩阵；本地验证和未覆盖项见 [审查报告](docs/REPOSITORY_AUDIT.md)。

### 新增

- 新增 [Python 3.15 迁移教程](Python/Modern%20Python/PYTHON_315_MIGRATION_GUIDE.md) 与只读检查脚本，说明编码、新类型、导入变化、兼容测试与回退；保留旧版教程。
- 新增 [Agent 评测教程](Python/Modern%20AI/AGENT_EVALUATION_GUIDE.md) 与标准库离线评测台，区分答案匹配、过程约束、工具错误与合成延迟。
- 新增 [DuckDB 数据分析教程](Python/Data%20Analysis/README.md)、固定 CSV 与查询脚本，讲解 SQL 聚合、参数绑定及可选临时 Parquet 往返。
- 新增工作流回归测试并接入统一检查；缺少 DuckDB 时三项集成测试明确跳过，未将 Python 3.15 专属片段标为已实测。

### 优化

- 更新首页、Python 专题导航、教程精选、知识地图及维护说明，不更改仓库最低运行版本或安装全局依赖。

## 2026-10-30

### 新增

- 依据本轮在线核验的官方资料新增 [MCP 工具协议教程](Python/Modern%20AI/MCP_TOOLS_GUIDE.md)，固定规范版本，配离线消息练习，区分协议错误、工具失败与安全授权。
- 新增 [混合检索与 RRF 教程](Python/Modern%20AI/HYBRID_RETRIEVAL_GUIDE.md)，配标准库加权融合与 Recall@K，明确手工排名和生产检索的区别。
- 新增 [CSS @scope 案例](HTML/Examples/scoped-css/README.md)，演示根、下界、继承与基础回退，并提供浏览器内计算样式检查。
- 新增协议与检索离线回归测试并接入统一检查，更新主题导航、知识地图与教程精选，保留旧案例入口。

## 2026-10-29

### 新增

- 新增 [当前代码教程精选](docs/CURRENT_CODE_TUTORIALS.md)，记录官方来源、核验日期、阅读路线与 Python 3.14 特性边界。
- 新增 [uv 项目工作流](Python/UV_WORKFLOW_GUIDE.md)，说明依赖声明、锁文件、环境同步、测试和安全练习范围。
- 新增 [Python 结构化并发](Python/Modern%20Python/README.md) 与标准库离线案例，覆盖 TaskGroup、失败清理、超时与外部取消。
- 新增 [可靠 Fetch 请求案例](HTML/Examples/reliable-fetch/README.md)，配本地数据、中文页面和离线测试，覆盖 HTTP/解析错误、超时、取消与旧响应竞态。

### 优化

- 将新教程接入首页、主题 README、docs 索引与知识地图，保留原有资料入口。
- 将新增并发和 Fetch 离线测试接入统一代码检查，不引入第三方测试依赖。

## 2026-10-19

### 修复

- 审查前沿案例扩展后，修复受限计算器、DPO 稳定损失、SSM 离散衰减、VLM 输入维度和算术修正一致性，并补充教学边界。
- 修复 WebGPU 工作组派发、设备资源释放和重复点击，校正 JavaScript 规范年份、特性检测、大整数与输入范围。
- 修正 GitHub CLI 助手的主分支保护、已暂存范围、工作流缓存与真实覆盖率执行。
- 修正 Docker 发行版软件源、服务依赖与持久化说明，UFW 条件安装，以及 Simulink 阶跃时刻、Coder 固定尺寸与 ONNX 预处理。
- 将离线数值回归测试接入统一检查，保留原有教程入口与源码。

## 2026-10-10

### 新增

- 新增 [RoPE 与分块注意力教程](<Python/Modern AI/ATTENTION_MECHANICS_GUIDE.md>) 和两个标准库案例，验证位置旋转恒等式、在线 Softmax 与完整注意力的一致性。
- 新增 [保形预测教程与案例](<Python/Neural Network/UNCERTAINTY_GUIDE.md>)，说明独立校准、有限样本分位数、边际覆盖与分布漂移。
- 新增 [Matlab Flow Matching 教程与案例](<Matlab/Modern Computing/FLOW_MATCHING_GUIDE.md>)，使用最小二乘学习速度场并以 ODE 和解析解对照采样。
- 新增 [Mathematica 梯度检查教程与案例](Mathematica/Examples/GRADIENT_CHECK_GUIDE.md)，用符号导数、中心差分和单步更新核对小网络梯度。

### 优化

- 将新增代码和中文讲解接入各目录索引、主题 README、仓库首页与知识地图。
- 补充官方资料用途、来源许可、运行环境和教学实现边界，不引入第三方源码包或模型权重。

## 2026-09-12

### 新增

- 新增根目录 [参与贡献指南](CONTRIBUTING.md) 与 Pull Request 模板，统一内容保留、来源标注、验证和安全要求。
- 新增 [仓库结构检查](.github/scripts/check-repository.py) 和 [一键全检入口](.github/scripts/check-all.ps1)，覆盖必要文件、跨平台路径冲突、生成文件、代码、文档与 Git 空白错误。
- 新增实际运行的 [Repository quality 工作流](.github/workflows/quality.yml)，让推送、Pull Request 与本地使用同一套检查。

### 优化

- 将维护文档和 GitHub Actions 教程统一到 `check-all.ps1`，并改进 PowerShell 检查脚本在 Windows 与 Linux 上的路径过滤。
- 扩充 `.gitignore`，覆盖常见 Python 测试、类型检查、覆盖率、Notebook 和前端构建缓存。
- 将重复的神经网络源码压缩包和 NSDBO 运行结果移出 Git 跟踪；展开后的源码、数据集、参考前沿和算法资料继续保留。
- 将生日页面入口从 `BirthdayIndex.html` 统一为 `index.html`，页面内容保持不变。
- 将 MOGWO 的 `untitled.m` 整理为 `plot_tradeoff_front.m`，保留原目标函数意图并修复输入维度、公式和绘图流程不一致的问题。

## 2026-09-01

### 新增

- 扩展 [Python 现代 AI 原理案例](<Python/Modern AI/README.md>)，新增贪心推测解码、分页 KV Cache 和 INT4 分组权重量化的标准库实现。
- 新增 [systemd 服务沙箱与凭据管理](Linux/docs/part2-system-admin/2.4-systemd-hardening.md)，覆盖安全审计、动态用户、文件系统限制、capabilities、credentials、验证和回滚。

### 优化

- 更新 Python、Linux、仓库首页和知识地图导航，明确区分教学模拟与生产推理实现，并把服务加固接入 VPS 学习路线。

## 2026-08-31

### 新增

- 新增 [GitHub 账号安全教程](Github/docs/part1-basics/1.4-account-security.md)，补充 2FA、Passkey、恢复码、SSH 密钥和访问令牌的区别与恢复检查。
- 新增 [Python 现代项目结构指南](Python/MODERN_PROJECT_GUIDE.md)，补充 `pyproject.toml`、`src` 布局、可编辑安装、依赖组和测试入口。
- 新增 [HTML 网页无障碍基础](HTML/Basics/1.9-accessibility-basics.md)，补充语义 HTML、图片替代文本、表单标签、键盘操作、焦点与 ARIA。
- 新增 [Linux UFW 与自动安全更新教程](Linux/docs/part3-network-ssh/3.3-firewall-updates.md)，说明远程启用防火墙的安全顺序、日志和 `unattended-upgrades` 检查。
- 新增 [Matlab 深度学习现代工作流指南](<Matlab/Neural Network/MODERN_WORKFLOW_GUIDE.md>)，解释 `train`、`trainNetwork`、`trainnet` 和 `dlnetwork` 的定位与迁移方法。
- 扩展 [Python 现代 AI 原理案例](<Python/Modern AI/README.md>)，新增 GQA、KV Cache 和稀疏 MoE Top-k 路由的标准库实现。
- 新增 [GitHub 构建证明教程](Github/docs/part5-advanced-tools/5.3-secure-releases.md) 与 [工作流模板](Github/examples/attested-release.yml)，覆盖 OIDC、Artifact Attestations、验证和不可变发布。
- 新增 [原生 UI 2026 实验台](HTML/Examples/native-ui-2026/README.md)，演示 Invoker Commands、CSS Anchor Positioning 和 Scroll-driven Animations。
- 扩展 [Matlab 现代计算案例](<Matlab/Modern Computing/README.md>)，增加 Fourier Neural Operator 频域算子与模态截断示例。

### 优化

- 更新根目录和各专题导航，将新增教程接入推荐阅读顺序，并保留已有案例与历史接口的可追溯入口。

## 2026-08-03

### 新增

- 新增 [Python 现代 AI 原理案例](<Python/Modern AI/README.md>)，使用标准库演示缩放点积注意力、BPE、迷你 RAG 检索和 LoRA 低秩更新。
- 新增 [现代 Web API 实验台](HTML/Examples/modern-web-apis/README.md)，演示 Web Components、Container Queries、Popover、View Transitions 和渐进增强。
- 新增 [Matlab 现代计算案例](<Matlab/Modern Computing/README.md>)，补充因果自注意力和物理约束损失脚本。
- 新增 [Mathematica 可运行案例](Mathematica/Examples/README.md)，补充图社区发现、符号化物理损失和轻量神经分类 `.wl` 源码。
- 新增 [GitHub Actions 自动检查教程](Github/docs/part5-advanced-tools/5.2-github-actions-ci.md) 与 Python 质量检查工作流模板。

### 优化

- 更新根目录、各主题 README、学习导读和知识地图，接通新增案例入口。
- 将 Wolfram Language 示例约定补充到代码规范和 `.editorconfig`。

## 2026-07-31

### 新增

- 新增仓库级 `.editorconfig`、`.gitattributes` 和 `.gitignore`，统一 UTF-8、换行、缩进与常见生成文件忽略规则。
- 新增 [示例代码规范](docs/CODE_STYLE.md)、[代码检查脚本](.github/scripts/check-code.ps1) 和无第三方依赖的 Python 静态检查器。
- 新增 [Python 自动化脚本统一运行与安全说明](Python/Auto_scripts/STANDARDIZED_USAGE.md)，说明预演模式、环境变量和标准化后的安全默认值。

### 优化

- 标准化 Python 示例：补充网络超时和 UTF-8 编码，移除通配符导入，更新 PyPDF2/Pillow API，并整理过长表达式。
- 加固批量脚本：文本替换、重命名、空目录清理和文件分类默认只预演，Excel 去重默认保留原文件，账号凭证改从环境变量读取。
- 修正 HTML 示例的语言、viewport、图片替代文本、按钮类型、交互状态和 CSS 注释写法。
- 修复 Matlab 函数文件名与主函数名不一致的问题，并使用 Matlab Code Analyzer 完成全目录静态扫描。

## 2026-06-23

### 新增

- 新增 [HTML 静态网页案例集合](HTML/Examples/README.md) 和 [HTML 优秀网页项目导读](HTML/EXTERNAL_REPOSITORIES.md)，包含作品集、产品落地页、餐厅展示页、轻量数据面板、交互组件和价格页等初学者可直接打开修改的案例。
- 新增 GitHub、Linux、Markdown、Python、Matlab、Mathematica 的学习导读，重点补充学习路线、概念解释、典型场景、常见误区和外部资源。
- 新增 [30 天学习计划](docs/30_DAY_PLAN.md)、[知识地图总览](docs/KNOWLEDGE_MAP.md)、[新手术语表](docs/GLOSSARY.md) 和 [文档维护者指南](.github/scripts/MAINTAINER_GUIDE.md)，增强仓库级学习入口和维护说明。
- 新增 GitHub、Linux、Markdown、Python、Matlab、Mathematica 常见问题文档，以及 [内容阅读指南](docs/READING_GUIDE.md)，方便新手按目标和报错快速定位内容。
- 新增 GitHub 真实场景、Linux VPS 运维、Markdown 写作进阶、Python 小项目路线、Matlab 案例阅读、Mathematica 专题学习和 [后续深入路线](docs/NEXT_STEP_ROUTES.md)，继续增强场景型学习内容。
- 新增 PR Review、VPS 基础安全、README 审查、Python 环境依赖、Matlab 数据绘图、Mathematica Notebook 和 [新手检查清单合集](docs/CHECKLISTS.md)，补齐新手执行前后的检查流程。
- 落实原文档中的悬空扩展建议：补齐 Matlab Basics 专题教程、Markdown 示例模板、Python 神经网络 CNN/框架学习入口，以及 Python 多目标优化 SPEA2/Pareto 可视化/完整算法扩展说明。
- 补强 Matlab Basics 中原先主要保留在旧笔记里的字符串/结构体/cell 和高阶绘图内容，新增独立新手专题教程。
- 落实练习和自动化脚本文档中的扩展建议：为 Python 练习补充异常处理版本，并为下载图片、删除空文件夹、批量重命名脚本补充失败记录或操作日志。

### 优化

- 更新根目录 README、各主题 README、docs 索引和学习路线，让新增学习内容能从首页和目录入口直接找到。

## 2026-06-21

### 新增

- 新增 [Python 优秀开源仓库导读](Python/EXTERNAL_REPOSITORIES.md)，介绍 walter201230/Python、TheAlgorithms/Python、geekcomputers/Python 的适合阶段和学习方式。
- 新增 Python 神经网络和多目标优化入门示例，包含梯度下降、感知机、逻辑回归、Softmax、RBF、时间序列、迷你卷积、自编码器、过拟合与正则化、模型保存加载、RNN 隐藏状态、MLP、Pareto 筛选、迷你 NSGA-II 和简化 MOEA/D，便于和 Matlab 算法目录对照学习。
- 新增 [学习记录模板](docs/STUDY_NOTES_TEMPLATE.md)，用于记录教程学习、脚本运行、报错排查和每周复盘。
- 新增 [新手常见问题排查手册](docs/TROUBLESHOOTING.md)，覆盖 Git、Python、Linux、Markdown、Matlab 常见报错和排查顺序。
- 新增 [新手练习题与自查答案](docs/PRACTICE_EXERCISES.md)，覆盖 Python、Linux、Git/GitHub 的基础练习。
- 新增 [Auto_scripts README 写作规范](Python/Auto_scripts/README_STYLE.md)，统一自动化脚本文档结构。
- 新增 [Matlab 示例运行索引](Matlab/EXAMPLE_RUN_INDEX.md)，整理多目标优化和神经网络案例的阅读入口。
- 新增 [Matlab 示例运行指南](Matlab/RUNNING_EXAMPLES.md)，说明运行案例前的路径、数据文件、工具箱和常见报错。
- 新增 [Python 自动化脚本依赖总览](Python/Auto_scripts/DEPENDENCIES.md)。
- 新增 Python 示例目录入口说明，包括图片抓取和图形小程序。
- 新增 Markdown 示例模板入口。

### 优化

- 更新仓库首页 README，补充学习路线、Mathematica 入口和维护文档入口。
- 优化 HTML Love 示例说明，补充查看方式、修改顺序和常见问题。
- 优化 Markdown 教程，补充 README 模板入口。
- 优化 Matlab、Python 目录索引，让新手更容易找到运行说明和依赖说明。

## 2026-06-18

### 新增

- 新增 [Learn 新手学习路线](docs/LEARNING_PATH.md)，按阶段说明 Markdown、GitHub、Linux、Python、HTML、Matlab、Mathematica 的学习顺序。
- 新增 [Markdown README 模板](Markdown/examples/readme-template.md)。

### 优化

- 更新主 README 的推荐入口和新手阅读顺序。
- 补充 docs 目录索引。

## 2026-06-17

### 新增

- 新增 GitHub 新手教程。
- 新增 Python 基础教程。
- 新增 Mathematica 基础教程。
- 新增 HTML 基础教程。
- 新增 Linux 新手地图。

### 优化

- 整理 Linux、Markdown、Matlab 等目录的教程结构。
- 增加文档检查脚本和文档整理规范。
