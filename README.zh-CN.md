<div align="center">

<img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/kivi-mark.svg" width="88" alt="kivi logo">

# kivi

**开源风控分析工具包**

覆盖评分卡项目全流程的工具包：<br>
计算时点正确的特征，筛选并分箱变量，拟合并刻度模型，完成校准，衡量各截断点的代价，监控并验证模型，并为其通过的贷款计提损失准备。

[![PyPI](https://img.shields.io/pypi/v/kivi?logo=pypi&logoColor=white&color=2f5bd3)](https://pypi.org/project/kivi/)
[![Downloads](https://img.shields.io/pypi/dm/kivi?color=0b7a70)](https://pypi.org/project/kivi/)
[![Documentation](https://github.com/gchensy/kivi/actions/workflows/docs.yml/badge.svg)](https://github.com/gchensy/kivi/actions/workflows/docs.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![pandas 2.0+](https://img.shields.io/badge/pandas-2.0%2B-150458?logo=pandas&logoColor=white)](https://pandas.pydata.org/)
[![文档：中文 | English](https://img.shields.io/badge/%E6%96%87%E6%A1%A3-%E4%B8%AD%E6%96%87%20%7C%20English-2f5bd3)](https://gchensy.github.io/kivi/)
[![License: MIT](https://img.shields.io/badge/license-MIT-0b7a70)](https://github.com/gchensy/kivi/blob/master/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/gchensy/kivi?style=social)](https://github.com/gchensy/kivi)

[English](https://github.com/gchensy/kivi/blob/master/README.md) · **简体中文**

[使用文档](https://gchensy.github.io/kivi/zh/) ·
[快速上手](https://gchensy.github.io/kivi/zh/getting_started/quickstart.html) ·
[用户指南](https://gchensy.github.io/kivi/zh/user_guide/index.html) ·
[API 参考](https://gchensy.github.io/kivi/zh/api.html) ·
[版本说明](https://gchensy.github.io/kivi/zh/release/index.html)

</div>

---

## ✨ 特性

- 🏦 **覆盖完整的信用风险模型。** 时点正确的特征、分箱与 WOE、变量筛选、拒绝推断、逻辑回归评分卡和专家评分卡及其校准（含保守性边际）、LGD 与 EAD、截断点与政策规则、模型监控、欧洲央行的验证检验、内部评级法资本，以及 vintage 分析和 IFRS 9 预期信用损失。
- 📐 **一次拟合，处处复用。** 分箱边界、类别分组、WOE 表、主标尺和截断点都在开发样本上拟合，之后原样用于每个后续样本。`FeatureSpec` 保存特征定义，`BinningSpec` 保存分箱边界、类别分组和 WOE 表，`ScorecardSpec` 保存包含分值、校准和主标尺的完整评分卡，都是带版本号的 JSON，供生产环境使用。
- 🧩 **不悄悄丢数据。** 缺失值、`-1` 这类特殊值和未见过的类别要么单独成组，要么报错；计数表在平滑后的占比旁边保留原始计数。
- ⚖️ **全面支持样本权重。** 在分箱、评估指标、模型拟合和各类报表中，整数权重都相当于重复相应的行；只有分位数边界不同，因为加权分位数不做插值。
- 🔁 **结果可复现。** 评分逐列相加，相同的申请人在任何计算机上都得到相同的评分；每个随机步骤都通过 `rng` 使用自己的种子，从不使用全局随机状态。
- 🧪 **有核对，有文档。** CI 把重新实现的算法与 scikit-learn、SciPy 和 statsmodels 对照，复现 Basel II 附件 5 的风险权重等公开表格，并把中英文文档中的每个示例都作为测试运行。

## 📊 图表示例

<table>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/zh/user_guide/woe_iv.html#charting-woe"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-woe.svg" alt="age 的 WOE 图"></a>
      <br><b>WOE 图</b>：每箱的客户占比、事件率与 WOE。
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/zh/user_guide/metrics.html#gains-table"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-gains.svg" alt="各分数段的事件率与增益曲线"></a>
      <br><b>增益</b>：各分数段的事件率与提升度，以及累计捕获的事件占比。
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/zh/user_guide/monitoring.html#a-monitoring-report"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-monitoring.svg" alt="评分每月的样本量、已知结果、Gini 和 PSI"></a>
      <br><b>模型监控</b>：评分每月的样本量、已知结果、Gini 和 PSI。
    </td>
    <td width="50%" valign="top">
      <a href="https://gchensy.github.io/kivi/zh/user_guide/vintage.html#vintage-curves"><img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/readme-vintage.svg" alt="多个放款批次按账龄的累计坏账率"></a>
      <br><b>Vintage 曲线</b>：各放款批次 90 天以上逾期的累计坏账率。
    </td>
  </tr>
</table>

`kivi.plotting` 可以由 kivi 的结果表直接绘制类似的图表以及其他十余种图表，见[图表指南](https://gchensy.github.io/kivi/zh/user_guide/plotting.html)。

## 🧭 工作流程

每一步都在开发样本上定义或拟合，再原样用于后续样本：

| 步骤 | 模块 | 主要函数 |
| --- | --- | --- |
| 计算特征 | `kivi.features` | `window_features`、`panel_features`、`FeatureSpec` |
| 分析候选变量 | `kivi.univariate` | `profile_table` |
| 分箱与编码 | `kivi.binning`、`kivi.woe` | `bin_edges`、`monotonic_edges`、`optimal_edges`、`chimerge_groups`、`ordinal_groups`、`woe_table`、`woe_trend`、`woe_transform` |
| 筛选与拟合 | `kivi.selection`、`kivi.reject_inference` | `vif_filter`、`selection_path`、`stepwise`、`logistic_regression`、`fuzzy_augmentation` |
| 刻度与评估 | `kivi.scorecard`、`kivi.metrics` | `points_table`、`roc_auc`、`roc_auc_interval`、`gains_table`、`expected_maximum_profit` |
| 校准 | `kivi.calibration` | `master_scale`、`assign_grades`、`jeffreys_test`、`central_tendency_shift`、`long_run_interval` |
| 估计 LGD 与 EAD | `kivi.lgd`、`kivi.binning` | `workout_lgd`、`conversion_factor`、`variance_edges`、`lgd_table`、`fractional_regression` |
| 决策 | `kivi.strategy`、`kivi.rules` | `cutoff_table`、`confusion_table`、`swap_set`、`expected_loss_table`、`rule_candidates`、`apply_rules`、`rule_table`、`rule_set_table` |
| 部署与监控 | `kivi.spec`、`kivi.scorecard`、`kivi.monitoring`、`kivi.stability` | `fit_spec`、`ScorecardSpec`、`monitoring_table`、`stability_table`、`information_table`、`csi_table`、`comparison_table` |
| 验证 | `kivi.calibration`、`kivi.metrics`、`kivi.vintage` | `default_rate_table`、`backtest_table`、`generalized_auc`、`migration_test`、`concentration_test` |
| 计算资本 | `kivi.capital` | `capital_requirement`、`conditional_pd`、`vasicek_fit`、`most_prudent_pd` |
| 跟踪贷款 | `kivi.vintage`、`kivi.lifetime` | `delinquency_panel`、`vintage_table`、`survival_table`、`transition_pd`、`conditional_matrix`、`expected_credit_loss`、`assign_stages` |
| 绘制结果 | `kivi.plotting` | `woe_chart`、`roc_chart`、`precision_recall_chart`、`gains_chart`、`profit_chart`、`monitoring_chart`、`comparison_chart`、`vintage_chart`、`survival_chart` |
| 导出报表 | `kivi.excel` | `write_table`、`write_workbook`、`ExcelReport`、`scorecard_report`、`monitoring_report` |

前几步体现了这一模式：一次定义特征并为每个样本计算，拟合一次分箱边界并用它对每个样本分箱，再计算指标。

<p align="center">
  <img src="https://raw.githubusercontent.com/gchensy/kivi/master/docs/_static/kivi-workflow.zh-CN.svg" width="820" alt="用 FeatureSpec 一次定义特征并为每个样本计算，用 bin_edges 拟合一次边界，用 pandas.cut 对每个样本分箱，再用 woe_table 和 psi_table 计算指标">
</p>

## 📦 安装

```bash
pip install kivi
```

需要 Python 3.11+、NumPy 1.24+ 和 pandas 2.0+。如需最新开发版，可使用 `pip install "git+https://github.com/gchensy/kivi"`。

`kivi.plotting` 的图表还需要 matplotlib 3.7+（`pip install "kivi[plot]"`），`kivi.excel` 的格式化 `.xlsx` 报表导出需要 xlsxwriter 3.1+（`pip install "kivi[excel]"`，嵌入图表请使用 `pip install "kivi[excel,plot]"`）。

> **从 0.2.x 升级？** 0.3 的 API 有较大变化，升级已有代码前请先阅读[迁移指南](https://gchensy.github.io/kivi/zh/release/migration.html)。

## 🚀 快速上手

```python
import pandas as pd
from kivi.binning import bin_edges
from kivi.datasets import load_bank
from kivi.stability import psi_table
from kivi.woe import woe_table

data = load_bank()                              # 4,521 位银行营销客户
reference, current = data.iloc[:3000], data.iloc[3000:]

edges = bin_edges(reference["age"], bins=5)     # 1. 只在基准样本上拟合
before = pd.cut(reference["age"], edges)        # 2. 每个样本复用同一组边界
after = pd.cut(current["age"], edges)

evidence = woe_table(before, reference["target"])  # 3. 计算指标
stability = psi_table(before, after)

print(evidence[["event", "non_event", "woe", "iv"]].round(3))
print(f"IV = {evidence['iv'].sum():.3f}, PSI = {stability['psi'].sum():.4f}")
```

```text
              event  non_event    woe     iv
bin
(-inf, 32.0]     90        612  0.114  0.003
(32.0, 36.0]     55        475 -0.125  0.003
(36.0, 42.0]     58        529 -0.180  0.006
(42.0, 51.0]     71        569 -0.050  0.001
(51.0, inf]      74        467  0.189  0.007
IV = 0.019, PSI = 0.0024
```

类别变量无需边界，可直接传入标签，也可先用 `category_groups`、`chimerge_groups` 或（对有序的水平）`ordinal_groups` 分组：

```python
jobs = woe_table(reference["job"], reference["target"])
print(f"IV(job) = {jobs['iv'].sum():.3f}")      # IV(job) = 0.137
```

## 📚 文档

[使用文档](https://gchensy.github.io/kivi/zh/)（[English](https://gchensy.github.io/kivi/en/)）包括[快速上手](https://gchensy.github.io/kivi/zh/getting_started/quickstart.html)、分十一章跟踪一个信用评分卡项目的[教程](https://gchensy.github.io/kivi/zh/tutorial/index.html)、按风险模型各个步骤逐页讲解的[用户指南](https://gchensy.github.io/kivi/zh/user_guide/index.html)、附有各函数共同约定的 [API 参考](https://gchensy.github.io/kivi/zh/api.html)，以及历次版本的[版本说明](https://gchensy.github.io/kivi/zh/release/index.html)。

## 🤝 参与贡献

```bash
git clone https://github.com/gchensy/kivi.git
cd kivi
python -m pip install -e '.[test,docs,lint]'              # 安装 kivi 及测试、文档和代码检查工具
pre-commit install                                        # 每次提交前运行 ruff 和 mypy
python -m pytest --cov                                    # 单元测试，并统计分支覆盖率
python -m sphinx -W -b doctest docs docs/_build/doctest   # 文档示例
python docs/build.py                                      # 中英文 HTML 文档
```

修改英文文档或 docstring 后，运行 `python docs/build.py --update-po`，并补全 `docs/locale/zh_CN/LC_MESSAGES/kivi.po` 中的新条目。翻译步骤和文档约定见[编写文档](https://gchensy.github.io/kivi/zh/development/documentation.html)，每个拉取请求都要通过的检查见[开发指南](https://gchensy.github.io/kivi/zh/development/index.html)。

## 📄 许可

源代码采用 [MIT 许可证](https://github.com/gchensy/kivi/blob/master/LICENSE)。内置的 Bank Marketing 数据由 S. Moro、P. Rita 和 P. Cortez（2014）发布，按 CC BY 4.0 授权，详见 [DATA-LICENSE.txt](https://github.com/gchensy/kivi/blob/master/DATA-LICENSE.txt)。

<div align="center">

<sub>如果 kivi 对你的模型有帮助，欢迎点一个 ⭐，让更多人看到它。</sub>

</div>
