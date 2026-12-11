# Muon 优化器入门

适合已经跑过[梯度下降](examples/linear_regression_gradient_descent.py)，想理解矩阵权重如何更新的读者。本例在 CPU 上训练两个相同的小网络，练习按参数用途分配优化器，并用独立样本核对训练效果。

代码入口：[muon_tiny_regression.py](examples/muon_tiny_regression.py)。

## 从梯度到矩阵更新

反向传播会为每个可训练参数计算梯度。对于本例的隐藏层 `Linear(2, 16)`，权重是一个 `16 × 2` 矩阵，梯度也具有相同形状。AdamW 根据每个坐标的梯度统计量调整更新。Muon 会先累计动量，再用 Newton–Schulz 矩阵迭代调整动量矩阵的奇异值，从而改变不同方向在更新中的相对贡献。调节的是更新方向和尺度，模型权重本身仍由训练决定。

本例调用 PyTorch 的 `torch.optim.Muon`。同一个模型中，隐藏层权重交给 Muon，输出层权重和两个偏置交给 AdamW。一次反向传播得到所有梯度，每个参数只由所属的优化器更新一次。

| 参数 | 形状 | 混合组的优化器 |
| :--- | :--- | :--- |
| 隐藏层权重 | `(16, 2)` | Muon |
| 隐藏层偏置 | `(16,)` | AdamW |
| 输出层权重 | `(1, 16)` | AdamW |
| 输出层偏置 | `(1,)` | AdamW |

## 运行并理解结果

示例使用 Python 3.11+，实测环境为 Python 3.13 和 PyTorch 2.11.0 CPU 版。在仓库根目录为本例创建独立环境。如果已有包含 `torch.optim.Muon` 的 PyTorch 环境，直接用该解释器运行脚本即可。安装命令需要联网，示例本身使用内存里的合成数据。

```powershell
python -m venv .venv-muon
.\.venv-muon\Scripts\python.exe -m pip install "torch==2.11.0" --index-url https://download.pytorch.org/whl/cpu
.\.venv-muon\Scripts\python.exe "Python/Neural Network/examples/muon_tiny_regression.py"
```

目标函数为 `sin(2*x1) + 0.5*x1*x2`。脚本先用一批样本训练，再用另一批样本计算均方误差。两组从相同初始权重出发，各更新 100 次。对照组全用 AdamW，混合组仅替换隐藏层矩阵的优化器，两个优化器各用示例设定的学习率。

| 评估集均方误差 | 一次 CPU 实测 |
| :--- | ---: |
| 初始 | 0.526177 |
| AdamW | 0.024935 |
| Muon + AdamW | 0.009501 |

核对两个最终误差都低于初始值。这组数值只对应当前合成任务、种子和超参数。若要比较优化器表现，需要分别调参并用多组种子重复实验。

## 阅读与排错

1. 先看 `deepcopy` 如何复制初始权重，再看 `hidden_weight` 和 `remaining` 如何划分参数。
2. 在 `train` 中按清空梯度、计算损失、反向传播、更新参数的顺序阅读。两个优化器共用一次 `backward()`。
3. 找不到 `Muon` 时，用运行示例的解释器检查 `torch.__version__`。若优化器报维度错误，检查是否误把偏置传给了 Muon。

源码和合成数据为独立编写。实现细节和支持范围可继续阅读官方 API 和技术报告。 [PyTorch Muon](https://docs.pytorch.org/docs/2.11/generated/torch.optim.Muon.html)、[Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982)

下一步可以通过符号与数值方法核对梯度，再回到这里观察优化器如何使用梯度。 [Mathematica 梯度检查](../../Mathematica/Examples/GRADIENT_CHECK_GUIDE.md)、[神经网络案例索引](README.md)
