# kivi 1.12 开发计划

1.11.0 已于 2026-11-29 发布，标签在 4f910db0。#127 使 `--merge-po` 改为三方合并，于 2026-11-30 合并为 d4cd9883。同一天，用户要求开始 1.12（“开始 1.12”）。

第一稿核对了 `kivi-1.11-roadmap.md` 第 6 节的两个候选，又从指南里仍然手写的计算中补充了一个候选。用户认为内容偏少，要求先核对另外三个小项（“Check them first”）。三项的来源如下：

- 缺失组和特殊值组太小时并入某个箱：2026-11-24 分箱差距分析中的一项；
- 有序类别只合并相邻等级：同上；
- 保守性调整（MoC）的指南一节：1.10 第 7 节。

本稿依次给出：

- 对全部候选的核对（第 1 节）；
- API 提案（第 2 节）；
- 会话安排（第 3 节）；
- 不做的内容（第 4 节）；
- 用户的决定（第 5 节）。

已经定下的事项本稿不再讨论：

- 1.10 第 9 节：不做 `stepwise` 的 AIC/BIC 准则（决定 11），不做 SQL 导出（决定 12），`kivi.po` 维持单文件（决定 13）；
- 1.8 第 5 节和 1.10 第 7 节中其他不排期的事项，理由不变。

1.12 是次版本，按 `compatibility.rst` 的规定：

- 只新增函数、关键字和一个格式版本，不新增依赖，最低版本不动；
- 已有的结果基本不变：类别列没有记录特殊值时，`special_share` 仍为 NaN（决定 4）。例外是像 1.11 那样给归了组的类别列传 `special` 的调用：1.12 记录这些特殊值，`summary` 的结果和 JSON 的格式版本随之改变，以 `changed` 片段发布（集成 PR 更正，见第 5.1 节决定 13）。

流程沿用 1.11：

- 用户审定 API 后再开工；
- 每个会话拥有一组文件，与其他会话不重叠，入口页由集成 PR 统一改写；
- 每个功能 PR 合并前做一次独立审阅，合并和发布都等用户的指示。

## 1. 核对

| 候选 | 现状 | 结论 |
| --- | --- | --- |
| 类别列的特殊值写入规格 | `fit_spec(special=)` 把有归组的类别列的每个特殊值单独成组，归组的拟合不考虑它们。但 `BinningSpec` 只接受数值列的特殊值（`__post_init__` 中的 `_entries(..., "numeric ")`），JSON 的类别列条目也没有 `special` 键。所以：(1) `summary()` 把这些组当作普通组，`special_share` 只能是 NaN；(2) 保存下来的规格不记录建模时哪些类别按特殊值处理，而数值列是记录的；(3) 没有归组的类别列传 `special` 会报错（“special names categorical columns without a grouping”）。银行数据的例子：`job`、`education` 和 `contact` 都以 `unknown` 为特殊值，用 `method="rare"` 拟合时，`job` 的 `min_bin_share` 是 `unknown` 组的 0.0084、`min_bin_events` 是 7，排除这一组后是 0.0509 和 38；`contact` 的 `unknown` 占 29.3% | 做，格式 3，见第 2.1 节 |
| `BinningSpec.summary(special=)` | 不改格式，但要把传给 `fit_spec` 的同一个字典再传一次，传错不报错，`summary` 的结果就静默地错了。保存的规格仍不记录特殊值 | 不做，见决定 2 |
| 缺失组太小时并入某个箱 | 规格里缺失值总是单独成组，WOE 由这一组自己的计数决定，`optimal_edges` 的 `min_bin_share` 和 `min_bin_events` 都管不到它，`summary()` 只报告 `missing_share`。实验：银行数据的 `balance` 随机缺失 1%（约 45 行、5 个事件），缺失与目标无关，真实 WOE 是 0；200 次中，缺失组 WOE 的标准差是 0.58，比 `balance` 各箱 WOE 的整个范围（−0.38 到 0.37）还宽。缺失 0.3% 时，24% 的样本中缺失组没有事件，WOE 只靠平滑。其他工具（见第 1.1 节）：都默认单独成组；scorecardpy 和 SAS 允许手工把缺失组并入一个箱，R 的 scorecard 在缺失率低于 `count_distr_limit` 时自动并入第一个箱，optbinning 在转换时默认给缺失组和特殊值组 WOE 0。kivi 现在只能在规格之外先 `fillna`，生产上要做同样的填充，而规格不记录这一步 | 做，手工指定，记入格式 3，见第 2.1 节 |
| 有序类别只合并相邻等级 | `chimerge_groups` 按 WOE 排序后合并相邻的组，不看类别本身的顺序；`category_groups` 把所有稀有类别并成一个 `"other"`。实验：模拟一个 8 级的工作年限（3000 行，真实违约率随年限单调下降），`chimerge_groups` 在 200 个样本中有 38 个给出不相邻的组（本稿没有记录模拟所用的违约率；`ordinal-groups` 会话按同样的设置重跑，得到 51 个，见 #132），例如把 `5-7y`、`10-15y`、`15y+` 并在一起，而把中间的 `7-10y` 与 `3-5y` 并成另一组。变通的做法是把类别换成整数编码，再用数值方法分箱，但这样规格里存的是编码上的切点：生产时要在规格之外做同样的编码，而且 `cat.codes` 把缺失值编为 −1，会静默落进最低的箱 | 做，见第 2.3 节 |
| `rule_candidates(include_missing=)` | 与 1.11 核对时相同：`profile_table` 的 `missing_lift` 给出每一列缺失值的风险，缺失规则写成 `frame[column].isna()` 即可 | 维持不做（1.11 决定 2） |
| 按期的信息值 | 对分数，`monitoring` 有 `monitoring_table`（AUC、Gini、KS）；对变量只有 `stability_table`（PSI），变量的区分能力随时间怎样变化，没有对应的表。指南 `woe_iv.rst` 的“Information value after supervised binning”一节用字典推导，逐列求开发样本和验证样本的 IV；教程 `monitoring.rst` 只看每月的 PSI | 做，见第 2.2 节 |
| IV 的置换检验 | `woe_iv.rst` 手写了 100 次打乱目标、重新拟合的循环 | 不做，见第 4 节 |
| MoC 的指南一节 | 1.10 第 7 节说一般估计误差“已有 `roc_auc_interval`、`jeffreys_test` 和 `most_prudent_pd` 等区间可用”，核对下来不成立（第 1.2 节）：ECB 要求的长期平均违约率的置信区间，kivi 没有一个函数能给出 | 做，指南一节加一个小函数，见第 2.4 节 |

### 1.1 其他工具怎样处理小的缺失组和特殊值组

2026-11-30 在各项目的源码和官方文档中核对：

- **scorecardpy（`woebin`）：** 缺失值作为一个特殊值单独成箱，`count_distr_limit` 只检查普通箱。可以手工合并：在 `breaks_list` 或 `special_values` 中写 `"6850%,%missing"`。合并的结果记在 `breaks` 中，`woebin_ply` 应用到新数据。
- **R 的 scorecard（`woebin`，0.4.2 起）：** 有 `missing_join = "left"`（默认）。缺失率在 0 和 `count_distr_limit` 之间时，自动分箱之后把缺失并入第一个箱；设为 `"right"` 并入最后一个箱，设为 `NULL` 不并。它只管缺失，不管其他特殊值。
- **toad（`Combiner`）：** 默认 `empty_separate=False`，把缺失填成 −1，与其他值一起参与分箱。
- **optbinning：** 缺失箱和特殊值箱总在普通箱之后，没有合并的参数。`transform` 默认 `metric_missing=0` 和 `metric_special=0`，也就是不管训练时的 WOE，一律给 0。
- **SAS Credit Scoring：** 默认把缺失值放进单独的组（“By default, missing values are assigned to their own group”），可以在交互分组中手工把 `_MISSING_` 与其他组合并。

没有一个工具按最接近的事件率或 WOE 自动合并。上面的实验也说明，小缺失组的事件率主要是噪声，按它选“最接近的箱”近乎随机。

### 1.2 MoC

2026-11-30 读了原文，以下条款都已核对：

- **EBA/GL/2017/16：** MoC 在第 4.4.3 节（第 41–52 段），1.10 第 7 节写的“第 4.4.4 节”有误。
  - 第 36、37 段把缺陷分为 A（数据和方法的缺陷）和 B（承保、政策和市场的变化）两类；第 43(b) 段另有 C，即一般估计误差。
  - C 至少按校准细分量化，应当“reflect the dispersion of the distribution of the statistical estimator”。说明部分写明，故意不提方差，“to not impose a fixed methodology”。
  - 第 45–47 段：最终的 MoC 是 A、B、C 三项之和，加在最佳估计上。C 必须为正，A 和 B 不为负。
  - 第 89 段：先计入推翻再校准，然后加 MoC，最后用下限。用主标尺时，MoC 加在主标尺的 PD 上。
  - 第 49–52 段：记录每项缺陷和它的量化方法，持续监测，分别报告三类；每年复核时，加入最新数据后，检查 C 是否仍然足够。
- **ECB 内部模型指南**（4.1 版，2026 年 6 月；第 19 章与 2025 年 7 月的 4.0 版相同，只删去了第 326 段）：
  - 第 325 段：按 EBA 第 36–52 段执行；MoC 反映等级或池一级的不确定性，加了 MoC 的估计仍须单调。
  - 第 327(a) 段：PD 的 C 类 MoC 基于各年一年期违约率的平均值 (ΣDR<sub>t</sub>)/T 的分布，主要由每年违约率的抽样误差和序列的长度决定，所以观测越少、序列越短，MoC 应当越大。机构必须处理各年违约率之间的相关，例如用重叠窗口计算违约率的情形。
- **中国 2023 年《商业银行资本管理办法》：** 未能取到原文，没有核对。

kivi 现在能做的：

- 长期平均违约率本身：`default_rate_table` 按年（或按季）取起点，再按等级求平均。
- `jeffreys_test` 和 `binomial_test` 给的是 p 值，不是区间，用于 EBA 第 87(a) 段的回测。
- `roc_auc_interval` 是 AUC 和 Gini 的区间，衡量的是区分能力，不是 PD 水平的估计误差，不属于 C 类。
- `most_prudent_pd` 给出各等级单调的上界，但只针对一期数据，它的 docstring 明确不处理多年的情形。
- 用 `vasicek_fit` 和 `conditional_pd` 可以模拟违约率的序列，但要自己写循环。

所以 ECB 第 327(a) 段要求的区间，kivi 没有。用 `vasicek_fit` docstring 中的 6 年违约率（假定每年 2000 个债务人）试算 90% 的上界：

| 做法 | 上界 | 上界减平均 |
| --- | --- | --- |
| 各年违约率的 t 区间 | 0.0182 | 0.0066 |
| 同上，用正态分位数代替 t | 0.0174 | 0.0057 |
| 把所有债务人年合在一起的二项上界（`most_prudent_pd`） | 0.0130 | 0.0014 |
| Vasicek 模拟，各年独立 | 0.0177 | 0.0060 |
| Vasicek 模拟，系统因子为 AR(1)，φ = 0.5 | 0.0203 | 0.0087 |

由此可见三点：

- 合并的二项上界只有约五分之一，因为它忽略了各年之间的系统性波动。
- 各年违约率正相关时，区间还要更宽。
- 没有违约的等级，各年违约率的标准差为 0，t 区间给出的 MoC 也是 0，违反 EBA 第 47(a) 段，这时要改用 `most_prudent_pd`。

文档里不能直接用 t 分位数：指南不导入 SciPy，也不用私有函数；而 6 年时 t 分位数是 1.48，正态分位数是 1.28，差得不少。

## 2. API 提案

名称都是暂定的，与 1.11 一样，在 PR 审阅时由用户确认。

### 2.1 规格格式 3：类别列的特殊值和缺失值的去向

格式 3 加两项内容：类别列的特殊值，以及缺失值并入哪一组。规格用到其中任一项时才写成格式 3，其余规格仍写成格式 1 或 2，按 `compatibility.rst` 的规则，“用能容纳它的最低格式版本写出”。`BinningSpec.FORMAT_VERSION` 变为 3。1.11 及更早的版本读到格式 3 时，报 `ValueError` 并指出版本，这是既定的规则。两项放在同一个格式版本中，免得 1.13 再升到格式 4。

`ScorecardSpec` 的 `binning` 字段带着分箱规格自己的格式版本，所以评分卡规格的格式仍是 1。嵌入格式 3 的分箱规格时，旧版本同样因分箱规格的格式版本而报错。

#### 2.1.1 类别列的特殊值

用法和签名都不变，`fit_spec(..., special={"job": ["unknown"]})` 的写法与 1.11 相同。

- **`fit_spec(special=)`：**
  - 有归组的类别列：每个特殊值照旧单独成组，不参与归组的拟合；规格把这些值记在 `spec.special[name]` 中。
  - 没有归组的类别列：现在报错，1.12 改为接受。标签本来就各自成组，记下来是为了 `summary` 能把这些组区分出来（决定 3）。
- **`BinningSpec.special`：**
  - 类别列只在有特殊值时才出现在其中，所以没有类别特殊值的规格，`special` 与 1.11 相同。
  - 构造时检查：每个特殊值必须单独成组。有归组时，它映射到只含它自己的组；没有归组时，它就是一个标签。
- **JSON：** 有特殊值的类别列条目加 `special` 键，编码与数值列相同。
- **`summary()`：**
  - 类别列的特殊值组与数值列的一样处理：不计入 `min_bin_share` 和 `min_bin_events`，`special_share` 是这些组的 `total_share` 之和。
  - 没有记录特殊值的类别列，`special_share` 仍为 NaN，与 1.11 相同（决定 4）。规格不能区分“没有特殊值”和“1.11 及更早的版本没有记录特殊值”，NaN 表示的就是“规格没有记录”。数值列从格式 1 起就记录特殊值，所以没有特殊值时为 0。

#### 2.1.2 `fit_spec(missing=)`：把缺失值并入一组

```python
fit_spec(..., missing: abc.Mapping[str, abc.Hashable] | None = None)
```

- **含义：** `missing={"balance": 0}` 表示 `balance` 的缺失值归入 0 所在的组。
  - 数值列：取值是一个数或一个特殊值，缺失值并入它所在的区间或特殊值组。
  - 类别列：取值是一个类别，缺失值并入它所在的组。
- **拟合：**
  - 切点和归组照旧不用缺失值拟合，所以给不给 `missing`，切点和归组都相同。
  - 只有表变了：缺失行计入指定的组，表里不再有缺失组。
  - 这与 R 的 scorecard 和 SAS 的做法一致：先分箱，再把缺失并进去。
- **应用：** `cut` 和 `woe_transform` 把缺失值放进同一组。开发样本没有缺失值时也是这样，所以生产上新出现的缺失值有明确的去向，不需要靠 `unseen`。
- **报错（`ValueError`）：**
  - 取值不能是缺失值；
  - 类别列的取值必须是归组中的类别；没有归组时，必须是表中的标签；
  - 取值所在的组必须在表中。
- **JSON：** 设了 `missing` 的列条目加 `missing` 键，编码与特殊值相同。
- **`summary()`：** 这样的列没有缺失组，所以 `missing_share` 为 0；合并进来的行计入所在组的 `min_bin_share` 和 `min_bin_events`。docstring 写明这一点。
- **默认：** `missing=None` 时，结果与 1.11 完全相同。
- **为什么手工指定，不自动合并：**
  - 并入哪一组是建模判断，例如缺收入按最低收入处理，属于保守的做法；
  - 按事件率自动选组，选的是噪声（第 1.1 节）；
  - `summary()` 的 `missing_share` 已经能提示哪些列的缺失组太小。

#### 2.1.3 共同的部分

- **其他方法：**
  - `select` 和 `replace_columns` 带上类别列的特殊值和 `missing`；
  - `replace_columns` 的列替换不变式照样成立。
- **测试：**
  - **金标准：** 新增格式 3 的文件 `tests/data/binning_spec_1.12.0.json` 和 `.woe.json`，内容包括：
    - 有归组和没有归组的类别列，各带特殊值；
    - 一个数值列和一个类别列设了 `missing`。

    文件由该 PR 的代码按 `test_spec_compat.py` docstring 中的命令写出，元数据版本为 1.12.0。发布后，与 v1.12.0 标签的代码写出的文件核对，两者应当相同。
  - **旧文件：** 0.6.0 和 0.8.0 的文件仍写出同样的 JSON。
  - **往返：** `fit_spec` → `to_json` → `from_json` 之后，`summary()` 与往返前完全相同；评分卡规格嵌入格式 3 的分箱规格后，往返结果也相同。
  - **`missing`：** 切点与不给 `missing` 时相同；表等于先 `fillna(value)` 再计数；整数权重等于重复行。

### 2.2 `kivi.monitoring.information_table`

```python
information_table(
    groups: pd.DataFrame,
    target: npt.ArrayLike,
    period: npt.ArrayLike,
    *,
    smoothing: float = 0.5,
    weights: npt.ArrayLike | None = None,
) -> pd.DataFrame
```

- **参数：**
  - `groups` 与 `stability_table` 的相同，通常是 `BinningSpec.cut` 的结果。
  - `target` 是二元标签，缺失值表示结果未知，与 `monitoring_table` 相同。
  - 参数顺序按 CLAUDE.md 的约定，数据在先，目标第二。`monitoring_table` 的 `target` 排在第三位，因为它是可选的；这里的 `target` 是必需的。
- **结果：**
  - 每期一行，索引名为 `period`；每个变量一列，列索引名为 `variable`，与 `stability_table` 同形。
  - 每一格是该期内该变量的 IV，即 `woe_table(groups.loc[rows, column], target[rows], smoothing=smoothing)["iv"].sum()`，其中 `rows` 是该期中结果已知的行。
- **口径：**
  - 每期的 WOE 用该期自己的计数，与 `woe_iv.rst` 中验证样本的算法相同；各期用的是同一套分组。
  - 开发样本和验证样本可以作为两“期”一起传入，这样就得到 `woe_iv.rst` 那张表。
- **特殊情况：**
  - 一期中已知结果只有一类时，这一格为 NaN。
  - 分类期间中没有观测的类别保留它的行，值为 NaN；权重和为零的期间不出现。这两条都与 `stability_table` 相同。
- **权重：** 频数权重，整数权重给出与重复行相同的表。
- **测试：**
  - 每一格等于该期的 `woe_table` 之和；
  - 整数权重等于重复行；
  - 结果与 `woe_iv.rst` 手写的表相同；
  - 输入检查与 `stability_table` 一致。

### 2.3 `kivi.binning.ordinal_groups`

```python
ordinal_groups(
    values: npt.ArrayLike,
    target: npt.ArrayLike,
    *,
    max_groups: int = 5,
    min_group_share: float = 0.05,
    min_group_events: float = 1,
    trend: typing.Literal[
        "auto", "increasing", "decreasing", "u_shaped", "inverted_u", "any"
    ] = "auto",
    special: npt.ArrayLike | None = None,
    weights: npt.ArrayLike | None = None,
) -> dict[abc.Hashable, abc.Hashable]
```

- **输入：** 有序的 categorical（`ordered=True`），等级的顺序取自类别的顺序。无序的输入报 `ValueError`，并提示改用 `chimerge_groups`。
- **算法：**
  - 每个等级是一个细箱，用 `optimal_edges` 的动态规划（`_best_binning`）在相邻等级的各种合并中，找出 IV 最大、并满足 `max_groups`、`min_group_share`、`min_group_events` 和 `trend` 的分组。
  - 与 `optimal_edges` 的唯一区别在细箱：不做分位数预分箱，等级本身就是细箱。等级数通常在几十以内，所以结果精确，用时可以忽略。
  - 参数名沿用 `chimerge_groups`（`max_groups`、`min_group_share`）和 `optimal_edges`（`trend`，`min_bin_events` 改为 `min_group_events`），平局规则与 `optimal_edges` 相同。
- **结果：**
  - 与 `chimerge_groups` 同形的字典（类别 → 组）。组名用 `", "` 连接组内的类别，与 `chimerge_groups` 相同。
  - 字典包含类别中的全部等级，开发样本中没有出现的等级也在内：按顺序归入它前面最近的有观测的等级所在的组；如果它排在所有有观测的等级之前，就归入第一组（决定 11）。
- **特殊值和缺失值：** 特殊值各自单独成组，不参与拟合，与 `chimerge_groups` 相同；缺失值不在字典中，由 `fit_spec` 和 `woe_table` 作为缺失组处理。
- **用法：** 拟合时把分组传给 `fit_spec`：

  ```python
  fit_spec(frame, y, groups={"tenure": ordinal_groups(frame["tenure"], y, trend="decreasing")})
  ```

  这是 1.11 的 `groups=` 路径，规格是格式 2，不需要新的格式；`cut`、`woe_transform`、`summary` 和 `replace_columns` 照常工作。
- **测试：**
  - 与穷举比较：等级数少时，枚举所有相邻划分，结果应与穷举的最优分组相同；
  - 每一组都由相邻的等级组成；
  - 整数权重等于重复行；
  - 第 1 节的模拟中，200 个样本都给出相邻的分组。

### 2.4 `kivi.calibration.long_run_interval` 和 MoC 的指南一节

```python
long_run_interval(
    table: pd.DataFrame,
    *,
    level: float = 0.9,
    lags: int = 0,
) -> pd.DataFrame
```

- **输入：**
  - `table` 是 `default_rate_table` 的结果，或者有同样索引（`start`、`grade`）和 `event_rate` 列的表，每个等级各期按时间排列。
  - 只读 `event_rate`，各期等权平均，即 EBA 第 81 段的算术平均。零售业务按期加权的平均不在范围之内（决定 12）。
- **结果：**
  - 每个等级一行，索引名为 `grade`。
  - 列为 `periods`、`estimate`（各期违约率的平均）、`se`（标准误）、`lower` 和 `upper`。`se`、`lower` 和 `upper` 与 `roc_auc_interval` 的列同名。
- **算法：**
  - 标准误用 Newey–West 估计，`lags` 是滞后期数。各期不重叠时取 0，这时就是 s/√T。按季取起点、看 12 个月的违约时，相邻的 4 期互相重叠，取 3（审阅后更正：Bartlett 权重下这样仍然偏小，见第 5.1 节决定 14）。
  - 区间用自由度为 T − 1 的 t 分布。t 分位数由 `_stats.beta_quantile` 求得，不依赖 SciPy。
  - 区间是双侧的还是单侧的，见决定 12。
- **特殊情况：**
  - 少于两期的等级，这一行为 NaN。
  - 各期都没有违约的等级，`se` 为 0，区间退化为一点。docstring 写明这时用 `most_prudent_pd`。
- **测试：**
  - 与 statsmodels 的 OLS（`cov_type="HAC"`）和 SciPy 的 t 分布交叉核对，按惯例放在本模块测试文件中，用 `importorskip`，由集成 PR 移入 `test_reference.py`；
  - `lags=0` 时等于手算的 t 区间；
  - 结果与等级的顺序无关。
- **指南一节“Margin of conservatism”：** 放在 `calibration.rst` 的“Calibrating to a central tendency”之后，包括五部分：
  1. **MoC 在哪一步：** 校准（`central_tendency_shift`、`fit_grade_pd`）之后，按等级加上 A、B、C 三项，最后用 `numpy.maximum` 加下限（EBA 第 45–47、89 段）。A 和 B 是机构的判断，指南只列出来；`default_rate_table` 的 `exited` 是 EBA 第 76 段偏差分析的输入。
  2. **C 类：** `default_rate_table(..., starts=...)` 后接 `long_run_interval`，MoC 是 `upper - estimate`。各等级加上 MoC 后，用 `cummax` 保持单调（ECB 第 325 段）。
  3. **违约很少或没有违约的等级：** 用 `most_prudent_pd` 作上界，并说明为什么合并的二项上界偏小。
  4. **各年之间的相关：** 重叠窗口用 `lags`。另外用 `vasicek_fit`、`conditional_pd` 和带种子的生成器，做一个 AR(1) 的敏感性检查。
  5. **复核：** 每年用 `jeffreys_test` 检验加 MoC 之前的 PD（ECB 第 246 段），加入新数据后重算区间（EBA 第 51(c) 段）。

  不写成函数的部分：A、B 两类，以及 MoC 的合计，都是机构的判断和简单的加法。

## 3. 会话与文件

| 会话 | 内容 | 拥有的文件 |
| --- | --- | --- |
| `spec-format-3` | 第 2.1 节 | `src/kivi/spec.py`、`tests/test_spec.py`、`tests/test_spec_groups.py`、`tests/test_spec_compat.py`、新增的 `tests/data/binning_spec_1.12.0*.json`、`docs/user_guide/spec.rst`、`docs/api/spec.rst`，片段 `docs/release/unreleased/spec-format-3.new.rst`。评分卡规格的往返测试写在 `tests/test_spec.py` 中，不改 `tests/test_scorecard.py` 和它的金标准文件 |
| `ordinal-groups` | 第 2.3 节 | `src/kivi/binning.py`、`tests/test_binning.py`（或新增 `tests/test_ordinal_groups.py`）、`docs/user_guide/binning.rst`、`docs/api/binning.rst`，片段 `docs/release/unreleased/ordinal-groups.new.rst` |
| `moc` | 第 2.4 节 | `src/kivi/calibration.py`、`tests/test_calibration.py`、`docs/user_guide/calibration.rst`、`docs/api/calibration.rst`，片段 `docs/release/unreleased/long-run-interval.new.rst` |
| 协调会话 | 第 2.2 节、本稿、集成 PR、发布 | `src/kivi/monitoring.py`、`tests/test_monitoring.py`、`docs/user_guide/monitoring.rst`、`docs/api/monitoring.rst`，片段 `docs/release/unreleased/information-table.new.rst`；集成 PR 的文件见下 |

- **为什么 `information_table` 不另开会话：** 它只新增一个函数，形状和输入检查都照搬 `stability_table`，范围与 1.11 的 `stepwise` 选项相当。
- **`ordinal-groups` 和 `spec-format-3`：** 前者只用 1.11 的 `groups=`，不改 `spec.py`，所以两个会话可以并行。
- **共享文件：** `kivi.po` 是唯一的共享文件，四个 PR 都会改它，冲突用 `--merge-po` 解决，并处理它列出的冲突和孤立条目。
- **集成 PR：** 功能 PR 都合并之后再开，内容包括：
  - `compatibility.rst`：
    - 格式列表加入格式 3；
    - `summary` 一行改写 `special_share` 和 `missing_share` 的说明；
    - 加入 `information_table` 和 `long_run_interval` 的结果。
  - `conventions.rst`：说明类别列的特殊值和 `missing`；
  - 术语表：“特殊值”一条加入类别列；
  - README 两种语言：
    - 分箱一行加入 `ordinal_groups`；
    - 监控一行加入 `information_table`；
    - 校准一行提到长期平均违约率的置信区间和 MoC；
    - 规格一行提到类别列的特殊值和缺失值的去向；
    - 路线图加 1.12 一行。
  - 指南 `woe_iv.rst`：开发样本和验证样本的 IV 改用 `information_table`；
  - 指南 `validation.rst`：在对应 ECB 验证报告的地方，指向 MoC 一节；
  - `test_reference.py`：移入 `long_run_interval` 的交叉核对；
  - 教程 `monitoring.rst`：加每月的 IV，并重新运行页面，更新印出的表和文中引用的数字；
  - CLAUDE.md：
    - `binning`、`spec`、`monitoring` 和 `calibration` 四条；
    - 删去“a format 3 that stores them is a 1.12 candidate”；
    - `--merge-po` 命令的注释改为三方合并的说法；
    - 设计稿列表加入本稿。
  - 本稿第 5 节记录用户的决定；
  - 集成片段。
- **各功能 PR 的说明：** 写明集成 PR 需要的术语、规则和表的列。

## 4. 不做的内容

- **`summary(special=)`：** 见第 1 节和决定 2。
- **按事件率自动合并缺失组，或像 R 的 scorecard 那样按阈值自动并入第一个箱：**
  - 前者选的是噪声（第 1.1 节）；
  - 后者并入哪一箱取决于切点的位置，与缺失值的风险无关。
  - kivi 让建模者在 `missing` 中明确指定，`summary()` 的 `missing_share` 提示哪些列需要考虑。
- **缺失组固定给 WOE 0（optbinning 的默认）：** 这样一个开发样本中出现过的组，WOE 就不再来自表中的计数。缺失与目标无关时，把缺失值并入中位数所在的组，效果相近。
- **把特殊值并入普通箱：** 一个很小的特殊值，可以不写进 `special`，让它与其他值一起参与分箱，即 toad 的做法。以后确有需要，可以用同样的键扩展。
- **`rule_candidates(include_missing=)`：** 1.11 决定 2 的理由不变，用户也没有提出新的需求。
- **IV 的置换检验函数：**
  - 指南里的写法只有几行：一个拟合加求 IV 的小函数，和一个 100 次的列表推导。
  - 改成函数，要么只支持一种拟合方法，要么复制 `fit_spec` 的全部选项（`bins`、`method`、`special`、`weights` 和各方法的约束），每列还要重拟合上百次；按 1.10 第 7 节的测量，`optimal_edges` 一次要 7 到 116 毫秒。
  - 验证样本上的 IV（第 2.2 节）是信用风险实务中更常用的检验，指南也是这样建议的。
- **用开发样本的 WOE 计算验证样本的 IV：**
  - 好处是能带出方向：WOE 反转时为负。
  - 但它不是 IV 的通常定义，与 `woe_iv.rst` 的算法也不同。WOE 是否反转，看该期的 `woe_table` 或 `woe_chart`。
- **有序类别的 ChiMerge 和单调合并：** `ordinal_groups` 用精确的动态规划，满足同样的约束（单调用 `trend`），所以不再给 `chimerge_groups` 加 `ordered` 选项。
- **二维分箱：** 仍按 1.8 第 5 节不排期。格式 3 用于本节以外的内容之后，二维分箱若要做，就要用格式 4。

## 5. 决定

2026-11-30，用户采纳全部十二条建议（“Yes, as recommended”）。“建议”一栏就是采用的内容。

| # | 问题 | 状态 | 建议 |
| --- | --- | --- | --- |
| 1 | 1.12 的范围 | 2026-11-30 已定 | 做规格格式 3（类别列的特殊值和 `fit_spec(missing=)`）、`monitoring.information_table`、`binning.ordinal_groups`，以及 `calibration.long_run_interval` 加 MoC 的指南一节 |
| 2 | 类别列的特殊值怎样进入 `summary` | 2026-11-30 已定 | 写入规格（格式 3），不用 `summary(special=)`。这样规格记录了建模时的处理，`summary` 不需要参数；代价是带类别特殊值的规格，1.11 及更早的版本读不了 |
| 3 | 没有归组的类别列传 `special` | 2026-11-30 已定 | 接受并记录，不再报错 |
| 4 | 类别列没有记录特殊值时的 `special_share` | 2026-11-30 已定 | 仍为 NaN，表示规格没有记录类别列的特殊值；记录了才给出比例。这样已有的结果都不变，往返前后也一致。另有两种做法，都不采用：(a) 一律为 0，与数值列相同，但 1.11 写出的、类别列带特殊值的规格载入后会显示 0，而那一组其实是特殊值，这要以 `changed` 片段发布；(b) 只对从格式 1、2 载入的规格给 NaN，但 1.12 拟合的、没有类别特殊值的规格仍写成格式 2，往返之后会从 0 变成 NaN |
| 5 | `information_table` 的口径 | 2026-11-30 已定 | 每期用自己的 WOE；一期只有一类时为 NaN；参数顺序为 `(groups, target, period)` |
| 6 | `rule_candidates(include_missing=)` | 2026-11-30 已定 | 维持不做 |
| 7 | 会话 | 2026-11-30 已定 | 开 `spec-format-3`、`ordinal-groups` 和 `moc` 三个会话；`information_table` 由协调会话自己做，四者并行 |
| 8 | 暂定名称 | 2026-11-30 已定 | `information_table`、`ordinal_groups`（参数 `min_group_events`）、`long_run_interval`、`fit_spec` 的 `missing`，以及格式 3 中的 `special` 和 `missing` 键，在 PR 审阅时确认 |
| 9 | 缺失值的去向 | 2026-11-30 已定 | `fit_spec(missing={column: value})` 手工指定，不自动合并；切点照旧不用缺失值拟合，只有表把缺失行计入指定的组；只管缺失值，不管特殊值 |
| 10 | MoC | 2026-11-30 已定 | 指南一节加 `long_run_interval` 一个函数；A、B 两类和合计只在指南中说明，不写成函数 |
| 11 | `ordinal_groups` 中没有观测的等级 | 2026-11-30 已定 | 归入它前面最近的有观测的等级所在的组，排在最前时归入第一组，并写进字典 |
| 12 | `long_run_interval` 的区间 | 2026-11-30 已定 | 双侧，与 `roc_auc_interval` 一致，`level=0.9` 时 `upper` 是 95% 的单侧上界；指南写明要 90% 单侧上界时传 `level=0.8`。各期等权，不支持 EBA 第 81 段零售业务的加权平均 |

### 5.1 实现与审阅中的决定

四个功能 PR 都经过独立审阅，审阅提出的修改由各自的作者完成，2026-11-30 依次合并：#131 `information_table`（6c7dc349）、#132 `ordinal_groups`（c824e194）、#133 `long_run_interval`（61f801b1）、#134 格式 3（56ef2f42）。实现时定下的口径：

- **`information_table`：** 计数为整数、平滑为默认值时与 `woe_table` 逐位相同；权重不是整数或用了别的平滑值时只到约 1e-12，因为 `_counts.shares` 的列求和顺序随数组的内存布局而变。不是类别的期间，权重总和为 0 时整行去掉。
- **`ordinal_groups`：**
  - 不是有序分类的输入（字符串、数字、无序分类）报 `ValueError`，不自动转换；
  - 所有行的权重都为 0 的水平，按没有观测处理（决定 11）；
  - 组的标签与 `chimerge_groups` 一样，列出组内的全部水平，没有观测的也在内。
- **`long_run_interval`：** 区间截在 0 和 1 之间；只有一期的等级保留 `periods` 和 `estimate`，其余三列为 NaN。
- **格式 3：**
  - `missing` 是 `BinningSpec` 的最后一个字段；
  - 每列的键依次为 `name`、`kind`、`edges`、`special`、`groups`、`missing`、`unseen`、`table`；
  - `ScorecardSpec` 仍是格式 1，内嵌的分箱规格可以是格式 3。

集成 PR 与第 3 节的两处出入：

- **教程按季度而不是按月给出 IV：** 一个月只有约 140 个违约，每月的 IV 跳动很大（`debt_to_income` 为 0.134、0.288、0.146），按季度约 430 个违约。
- **`compatibility.rst` 中 `summary` 一行没有改写：** 这一行只列出列名，列名没有变化；`special_share` 和 `missing_share` 的含义写在 `summary` 的 docstring 和规格指南中。

2026-11-30，用户采纳了审阅后的建议（“Yes, as recommended”）。其中两条改变了本稿的说法：

| # | 问题 | 决定 |
| --- | --- | --- |
| 13 | 1.11 式调用中类别列的特殊值 | 决定 4 说“已有的结果都不变”，这不对。1.11 中给归了组的类别列传 `special` 的调用，1.12 会记录这些特殊值：`summary` 把这几组排除在 `min_*` 之外并给出 `special_share`，JSON 写成格式 3，1.11 读不了。分组、表和编码都不变，从格式 1、2 的文件载入的规格也照旧。以 `changed` 片段发布 |
| 14 | `long_run_interval` 的 `lags` | Bartlett 权重会打折重叠窗口带来的相关：滞后阶数等于重叠的期数时，标准误仍然偏小，MA(3) 的窗口即使序列很长也只有真值的约 0.83。文档不再说 `lags=3` 能处理季度重叠；指南改用不重叠的年度窗口，长的重叠序列要取远大于重叠的滞后阶数 |

## 6. 1.12 之后

- **按需立项：** 1.13 起不再预排功能版本，范围来自实际使用中的需求、GitHub issue 和监管文件的修订。每一项照旧：设计稿，用户审定 API，开会话实现，独立审阅，集成，发布。
- **最低 Python 3.12：** Python 3.11 的支持期到 2027 年 10 月结束。按 `releasing.rst`，在那之前的最后一个次版本用 `changed` 片段预告。
- **公平性检查：** 2027 年年中再评估（1.10 决定 8）。
- **其他不排期的事项：** 见 1.8 第 5 节和 1.10 第 7 节。其中分量最大的是二维分箱，做之前要先定两件事：是否以可选 extra 引入 SciPy 的 `milp`，以及新的格式版本。
