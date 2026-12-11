# Polars 惰性查询与查询计划

适合会读取 CSV、想理解 DataFrame 怎样执行筛选和汇总的读者。先用五条订单手算结果，再对照优化前后的查询计划，认识过滤下推和列裁剪。

代码入口：[polars_lazy_sales.py](polars_lazy_sales.py)。

## 从订单问题写出查询

场景是统计购买数量达到门槛的订单，按类别汇总销量和销售额。本例沿用 DuckDB 教程的固定 CSV。金额使用整数分。

| 操作 | Polars 表达式 | 对应 SQL |
| :--- | :--- | :--- |
| 读取本地 CSV | `scan_csv` | `FROM` |
| 按每笔订单的数量筛选 | `filter` | `WHERE` |
| 按类别分组并求和 | `group_by().agg()` | `GROUP BY` 与 `SUM` |
| 排列汇总结果 | `sort` | `ORDER BY` |

`read_csv` 会立即读出 DataFrame。`scan_csv` 返回 LazyFrame，后续调用先构建计划。等到 `collect()`，引擎才执行查询并返回结果表。列类型在源码里显式声明，过滤阈值接受 `1` 到 `2**63 - 1` 的整数，与数量列的 `Int64` 类型匹配。

## 查看计划并验证汇总

在仓库根目录执行以下命令。安装依赖时需要联网，运行示例时只读取仓库中的 `sales.csv`，结果打印到终端。

```powershell
python -m venv .venv-polars
.\.venv-polars\Scripts\python.exe -m pip install "polars>=1.30,<2"
.\.venv-polars\Scripts\python.exe "Python/Data Analysis/polars_lazy_sales.py"
```

在 Polars 1.44.2 的实测中，优化后的 CSV 扫描同时显示 `PROJECT 3/4 COLUMNS` 和 `SELECTION: col("quantity") >= 2`。从计划底部往上读，可以观察两项变化：

- **过滤下推**。扫描阶段处理 `quantity >= 2`，减少交给后续聚合的行。
- **列裁剪**。汇总只需要类别、数量和单价，优化后计划可显示 `PROJECT 3/4 COLUMNS`，不把订单 ID 传给下游。CSV 读取仍需解析文本边界，查询计划无法单独证明实际节省了多少磁盘读取。

计划文本随 Polars 版本变化。默认门槛为 2，汇总应得到以下结果。

| 类别 | 销量 | 金额（分） |
| :--- | ---: | ---: |
| courses | 2 | 9800 |
| books | 2 | 7000 |
| tools | 3 | 3600 |

课程类的另一笔订单数量为 1，因此在聚合之前被过滤。脚本用立即读取的 DataFrame 重做同一份汇总并逐项比较，确认惰性执行与立即执行结果相同。

## 修改一个参数再观察

把 `--min-quantity` 设为 `1`，应恢复 DuckDB 教程的默认汇总。设为 `4`，应得到空表。门槛约束每一笔订单，若要过滤类别总销量，应在聚合之后按 `units` 筛选。五行数据适合验证计算逻辑，测量性能需要有代表性的数据规模和重复实验。

安装后提示找不到 Polars 时，先核对创建虚拟环境、安装和运行时使用的是同一个解释器。`explain()` 负责显示计划，表格结果由 `collect()` 返回。

示例依据官方 API 独立编写。 [Polars 优化说明](https://docs.pola.rs/user-guide/lazy/optimizations/)、[scan_csv 文档](https://docs.pola.rs/api/python/stable/reference/api/polars.scan_csv.html)、[explain 文档](https://docs.pola.rs/api/python/stable/reference/lazyframe/api/polars.LazyFrame.explain.html)

想复习同一查询的 SQL 版本，可使用原订单样本进行对照。 [DuckDB 数据分析入门](README.md)
