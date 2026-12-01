# kivi 1.11 开发计划

1.10.0 已于 2026-11-28 发布，标签在 0c248cc8。同一天，用户要求开始 1.11（“开始 1.11”）。`kivi-1.10-roadmap.md` 第 6.1 节列了五个候选，都来自草稿 `kivi-1.11-workflow-and-perf.md`，并约定开工前由用户审定 API。本稿把每个候选与 master（0c248cc8）的代码和文档逐一核对（第 1 节），给出 API 提案（第 2 节）、会话安排（第 3 节）和待定的决定（第 5 节）。

1.10 第 9 节已经定下的事项本稿不再讨论：

- 不做 `stepwise` 的 AIC/BIC 准则（决定 11）；
- 不做 SQL 导出（决定 12）；
- `kivi.po` 维持单文件（决定 13）；
- L2 正则化等草稿项不排期（第 7 节）。

1.11 是次版本：只新增函数、方法和可选关键字，现有调用的结果不变（唯一的例外是加权规则表的最后几位，见第 5.1 节决定 9），不新增依赖，最低版本不动。流程沿用 1.10：

- 用户审定 API 后再开工；
- 每个会话拥有一组文件，与其他会话不重叠；入口页由集成 PR 统一改写；
- 每个功能 PR 合并前做一次独立审阅；合并和发布都等用户的指示。

## 1. 核对

| 候选 | 现状 | 结论 |
| --- | --- | --- |
| `rules.apply_rules` | `user_guide/rules.rst` 自己写了 9 行的 `as_rules`，把 `rule_candidates` 的候选表变成布尔列，在开发样本和验证样本上各用一次；`rule_candidates` 的 Notes 也照这个表达式说明计数口径。漏掉特殊值的排除，特殊值就会算作命中，这个错误不报错 | 做 |
| `rule_candidates(include_missing=)` | `univariate.profile_table` 已经给出每一列（数值列和类别列）的 `missing_share`、`missing_event_rate` 和 `missing_lift`。缺失规则就是 `frame[column].isna()`，`rule_table` 可以直接计量 | 不做，见第 4 节 |
| `BinningSpec.summary()` | 指南 `spec.rst`、教程 `binning.rst` 和 `model.rst` 都用 `{column: table["iv"].sum() for ...}` 逐列求 IV；箱数、WOE 趋势、最小的箱和缺失占比没有一张表可看 | 做 |
| `BinningSpec.replace_column(...)` | `fit_spec` 的 `bins` 字典已经能给一列指定切点，且各列独立拟合。缺的是两件事：(1) 把重拟合的一列放回已有的规格；(2) 人工指定类别归组。`method` 只有 `"rare"` 和 `"chimerge"` 两种自动归组；先用 `group_categories` 归好再拟合，规格里就没有原始类别到组的映射，生产上无法用规格分组 | 做，但改为 `fit_spec(groups=)` 加 `BinningSpec.replace_columns(other)`，见第 2.3 节 |
| `stepwise(include=, max_variables=)` | 现在无法强制保留变量，也无法限制入模变量数；只能手工比较 `selection_path` 的结果 | 做 |

## 2. API 提案

名称都是暂定的，与 1.10 一样，在 PR 审阅时由用户确认。

### 2.1 `kivi.rules.apply_rules`

```python
apply_rules(
    frame: pd.DataFrame,
    rules: pd.DataFrame,
    *,
    special: abc.Mapping[str, npt.ArrayLike] | None = None,
) -> pd.DataFrame
```

- **`rules`：** `rule_candidates` 的结果或其中几行，也可以是自己写的表。要有 `variable`、`operator` 和 `threshold` 三列，行索引是规则名，不能重复。其他列（`hits`、`lift` 等）不读。
- **运算符：** 只接受 `rule_candidates` 产生的 `">"` 和 `"<="`，其他运算符报 `ValueError`。以后要加 `">="`、`"<"` 等运算符，不会破坏兼容性。
- **结果：** 行索引与 `frame` 相同，每条规则一列 `bool`，列名取规则名，列的顺序与 `rules` 的行相同。结果可以直接传给 `rule_table` 和 `rule_set_table`。
- **缺失值和特殊值：** 与 `rule_candidates` 的口径相同：缺失值和 `special` 中的代码不命中任何规则（False）。特殊值用 `_special.special_positions` 匹配，与 `rule_candidates` 一致。
- **`special` 的列：** `special` 只需指明 `frame` 中的列；没有规则用到的列，它的代码不起作用。这样传给 `rule_candidates` 的 `special` 可以原样传入，即使只选了部分候选。
- **报错：** `variable` 不是 `frame` 的列、不是数值列或是布尔列时报 `ValueError`，`threshold` 不是有限数时也报 `ValueError`。
- **不变量（测试）：** 在开发样本上，`rule_table(apply_rules(dev, candidates, special=sp), target, weights=w)` 的 `hits`、`hit_rate`、`known`、`event`、`event_rate` 和 `lift` 与 `candidates` 逐行完全相同，加权和不加权两种情况都成立。
- **文档：** 指南 `rules.rst` 中的 `as_rules` 改用 `apply_rules`；印出的表不变，这一点本身就是对上述不变量的检查。

### 2.2 `BinningSpec.summary()`

```python
spec.summary() -> pd.DataFrame
```

- **结果：** 每列一行，索引名为 `variable`，顺序与 `spec.columns` 相同。只读规格中的表，不需要数据。
- **列**（名称沿用 `profile_table` 和 `optimal_edges` 已有的说法）：
  - `kind`：`"numeric"` 或 `"categorical"`；
  - `bins`：表的行数，含特殊值组和缺失组；
  - `iv`：该列表中 `iv` 列之和；
  - `trend`：数值列取 `woe.woe_trend` 的结果，类别列和没有区间行的数值列为 None；
  - `min_bin_share`：区间组或类别组中最小的 `total_share`；
  - `min_bin_events`：区间组或类别组中 `min(event, non_event)` 的最小值。它与 `optimal_edges(min_bin_events=)` 同义，为 0 的组说明 WOE 用到了平滑；
  - `missing_share`：缺失组的 `total_share`，没有缺失组时为 0；
  - `special_share`：特殊值组的 `total_share` 之和，没有特殊值组时为 0。
- **口径：** `min_bin_share` 和 `min_bin_events` 不计缺失组和特殊值组。分箱函数的约束只作用于参与拟合的值，缺失组和特殊值组的大小由 `missing_share` 和 `special_share` 单独报告。
- **兼容性：** 列名和列的顺序是公开的，由集成 PR 写入 `compatibility.rst`。

### 2.3 `fit_spec(groups=)` 和 `BinningSpec.replace_columns(other)`

草稿的 `replace_column(column, frame, target, *, edges=, groups=, special=, unseen=, weights=)` 重复了 `fit_spec` 的一部分参数。它也只覆盖人工切点和人工归组两种情况：想用另一种方法（比如带 `trend="u_shaped"` 的 `"optimal"`）重拟合一列，就做不到。本稿改为两步，各自可以单独使用：

```python
fit_spec(..., groups: abc.Mapping[str, abc.Mapping[abc.Hashable, abc.Hashable]] | None = None)
spec.replace_columns(other: BinningSpec) -> BinningSpec
```

- **`fit_spec(groups=)`：**
  - 作用：给类别列指定人工归组（类别 → 组，与 `category_groups` 的结果同形），规格记下这个归组，`BinningSpec.cut` 在任何样本上都用它分组。
  - 与 `method` 的关系：同一列不能既在 `groups` 中，又在 `method` 中指定自动归组，否则报 `ValueError`。
  - 新类别：仍由 `unseen` 处理，包括 `{"group": label}`。
  - 格式：有归组的规格是格式 2，与 `"rare"` 和 `"chimerge"` 的结果相同，JSON 格式不变。
- **`replace_columns(other)`：**
  - 结果：用 `other` 的各列替换本规格的同名列，位置不变，其余列原样保留，返回新的规格。
  - 报错：`other` 的列必须都在本规格中；两者的 `smoothing` 必须相同，否则 WOE 不可比。违反任一条都报 `ValueError`。以后若要允许追加新列，放宽这条报错不会破坏兼容性。
  - `kivi_version`：取 `other` 的版本，因为替换后的列由它拟合。
- **用法：** 人工调整一列的切点，就用开发样本把这一列重新拟合，再替换回去：

  ```python
  spec = spec.replace_columns(
      fit_spec(dev, y, columns=["age"], bins={"age": [-np.inf, 25, 40, np.inf]}, weights=w)
  )
  ```

  规格不记录权重，所以重拟合时要传入与原来相同的 `weights` 和 `special`，docstring 要写明这一点。
- **不变量（测试）：** 用改过的 `bins` 一次拟合全部列，与先拟合再 `replace_columns` 得到的规格，除 `kivi_version` 外完全相同，因为 `fit_spec` 各列独立拟合。

### 2.4 `stepwise(include=, max_variables=)`

```python
stepwise(
    X, target, *, p_enter=0.05, p_remove=0.10, direction="both", positive=True,
    include: abc.Sequence[abc.Hashable] | None = None,
    max_variables: int | None = None,
    weights=None,
)
```

- **`include`：** 业务或监管要求保留的变量，用 `X` 的列标签指定（数组输入时是列的位置 0、1、…）。
  - 向前和双向选择：从这些变量出发；
  - 向后剔除和双向选择：永不剔除它们；
  - 它们不受 `p_enter` 和 `p_remove` 约束，并且总在结果中。
- **`positive=True`：** 同样约束 `include` 中的变量，候选变量进入后扩展模型的全部系数都要为正。只含 `include` 的起点模型若已有不为正的系数，向前和双向选择报 `ValueError`，并指出是哪些变量。向后剔除时，若剔除到最后仍有 `include` 中的变量系数不为正，同样报 `ValueError`。起点模型分离两类时报 `SeparationError`，与向后剔除对全模型的处理相同。
- **`max_variables`：** 选出的变量数（含 `include`）不超过它，要求是正整数且不小于 `len(include)`。
  - 向前和双向选择：变量数达到上限后，不再接受新变量；
  - 向后剔除：p 值都已低于 `p_remove`，但变量数仍超过上限时，继续剔除 p 值最大的变量，直到不超过上限。这样“结果不超过 `max_variables`”在三个方向上都成立（决定 4）。
- **默认值：** `include=None` 和 `max_variables=None` 时，结果与 1.10 完全相同；现有测试和教程印出的结果就是检查。
- **测试：**
  - 与穷举比较：对小的设计矩阵逐一检查约束，包括 `include` 中的变量总在结果中、变量数不超过上限、`positive=True` 下所有系数为正；
  - 与重复行比较：整数权重与重复行给出相同的选择。

## 3. 会话与文件

| 会话 | 内容 | 拥有的文件 |
| --- | --- | --- |
| `rules-apply` | 第 2.1 节 | `src/kivi/rules.py`、`tests/test_rules.py`、`docs/user_guide/rules.rst`、`docs/api/rules.rst`、片段 `docs/release/unreleased/apply-rules.new.rst` |
| `spec-editing` | 第 2.2、2.3 节 | `src/kivi/spec.py`、`tests/test_spec.py`、`tests/test_spec_groups.py`、`docs/user_guide/spec.rst`、`docs/api/spec.rst`、片段 `docs/release/unreleased/spec-editing.new.rst`；不改 `tests/data/binning_spec_*.json` 和 `tests/test_spec_compat.py` |
| 协调会话 | 第 2.4 节、本稿、集成 PR、发布 | `src/kivi/selection.py`、`tests/test_selection.py`、`docs/user_guide/selection.rst`、`docs/api/selection.rst`、片段 `docs/release/unreleased/stepwise-options.new.rst`；集成 PR 的文件见下 |

- **为什么 `stepwise` 不另开会话：** 它只改一个文件，范围与 1.10 的 `vif_filter` 提速相当。由协调会话来做，可以少开一个会话；在等待另两个会话的空档里做。
- **共享文件：** `kivi.po` 是唯一的共享文件，冲突用 `--merge-po` 解决。三个 PR 都会改它。
- **集成 PR：** 功能 PR 都合并之后再开，内容包括：
  - `compatibility.rst` 写入 `summary()` 的列和 `apply_rules` 的结果；
  - README 两种语言的 API 表加入 `apply_rules`，功能描述提到 `summary`、`replace_columns` 和 `include`；
  - 教程 `binning.rst` 和 `model.rst` 的逐列 IV 改用 `spec.summary()`，并重新运行页面，更新印出的表和引用的数字；
  - CLAUDE.md 的模块地图更新 `rules`、`spec` 和 `selection` 三条，设计稿列表加入本稿；
  - 本稿第 5 节记录用户的决定；
  - 集成片段。
- **各功能 PR 的说明：** 写明集成 PR 需要的术语、规则和表的列。

## 4. 不做的内容

- **`rule_candidates(include_missing=)`：** 第 1 节已核对，筛查缺失值的风险是 `profile_table` 的 `missing_lift` 的用途，对每一列（包括 `rule_candidates` 不搜索的类别列）都给出。要把缺失值写成规则，`frame[column].isna()` 一行就够，`rule_table` 和 `rule_set_table` 照常计量。加进 `rule_candidates` 还要定义新的运算符和规则名，并让 `apply_rules` 认识它，增加的东西多于解决的问题。若用户希望缺失规则与阈值规则排在同一张候选表里，可以在 1.12 再议（决定 2）。
- **草稿中 `apply_rules` 的 `"in"` 运算符（类别规则）：** `rule_candidates` 不搜索类别列，类别规则由使用者自己写成布尔列；`apply_rules` 只负责把候选表应用到新样本。
- **草稿中 `stepwise` 的 AIC/BIC：** 1.10 决定 11 已定，不做。

## 5. 决定

2026-11-28，用户采纳全部八条建议（“Yes, as recommended”）。“建议”一栏就是采用的内容。

| # | 问题 | 状态 | 建议 |
| --- | --- | --- | --- |
| 1 | 1.11 的范围 | 2026-11-28 已定 | 做 `apply_rules`、`BinningSpec.summary()`、`fit_spec(groups=)` 加 `BinningSpec.replace_columns(other)`、`stepwise(include=, max_variables=)` |
| 2 | `rule_candidates(include_missing=)` | 2026-11-28 已定 | 不做；缺失值的风险看 `profile_table` 的 `missing_lift`，规则写成 `isna()` |
| 3 | 人工调箱的 API | 2026-11-28 已定 | 用 `fit_spec(groups=)` 加 `replace_columns(other)`，不用草稿的 `replace_column(column, frame, target, *, edges=, groups=, ...)`：一条拟合路径，任何方法和选项都能重拟合一列 |
| 4 | `max_variables` 在向后剔除中的作用 | 2026-11-28 已定 | 继续剔除 p 值最大的变量，直到不超过上限，使三个方向的结果都不超过上限 |
| 5 | `include` 与 `positive=True` | 2026-11-28 已定 | `include` 中的变量也要系数为正，做不到时报 `ValueError` 并指出变量，不静默放过 |
| 6 | `summary()` 中最小箱的口径 | 2026-11-28 已定 | `min_bin_share` 和 `min_bin_events` 不计缺失组和特殊值组，二者另有 `missing_share` 和 `special_share` |
| 7 | 会话 | 2026-11-28 已定 | 开 `rules-apply` 和 `spec-editing` 两个会话并行；`stepwise` 由协调会话自己做 |
| 8 | 暂定名称 | 2026-11-28 已定 | `apply_rules`、`summary`、`replace_columns`、`groups`、`include`、`max_variables`，在 PR 审阅时确认 |

### 5.1 实现与审阅中的决定

`stepwise` 的 PR #124 和两个会话的 PR #125、#126 都经过独立审阅，审阅提出的修改由各自的作者完成。三个 PR 于 2026-11-29 合并，合并提交依次为 a1cc2c1a、a4f85821 和 3e09e632。决定 5 在实现时的口径如下：

- **何时报错：** 只有 `include` 单独组成的模型有不为正的系数时，才报 `ValueError`，三个方向都在选择开始之前检查。
- **选择过程中：** 如果某一步使 `include` 中某个变量的系数变为不为正，就让自由变量中 z 最小的一个离开。这样双向选择也不会在中途报错。

2026-11-29，用户采纳了审阅后的以下建议（“Yes, as recommended”）：

| # | 问题 | 决定 |
| --- | --- | --- |
| 9 | `rule_table` 的加权求和 | 每条规则只对它选中的行求和（成对求和），与 `rule_candidates` 一致，所以在拟合候选规则的样本上，`rule_table(apply_rules(...))` 精确给出候选规则的计数。`rule_set_table` 也这样求和：第一条规则的新增命中精确等于它的命中，最后一条规则的新增命中精确等于它的独有命中。非整数权重下，两张表的最后几位会变化，作为修正（`fixed`）发布；不加权或权重为整数时结果不变 |
| 10 | `apply_rules` 中的无穷值 | 当作数字比较：`inf` 大于任何阈值，`-inf` 小于或等于任何阈值，与手写的 `x > t` 一致。`binning.cut` 则拒绝不是特殊值的无穷值，因为 `pd.cut` 会把 `-inf` 留在所有区间之外 |
| 11 | `apply_rules` 的 `special` 中没有规则用到的列 | 忽略，样本中没有这一列时也一样，但其中的特殊值照常检查。这样 `rule_candidates` 的 `special` 可以原样传入 |
| 12 | 类别列的特殊值与 `summary()` | 规格只记录数值列的特殊值，类别列的特殊值和其他类别一样是分组中的组，所以计入 `min_bin_share` 和 `min_bin_events`。类别列的 `special_share` 为 NaN，表示规格不知道，而不是 0。银行数据中 `job` 的 `unknown` 组（25 行）因此成为 `job` 最小的组，文档写明了这一点 |

## 6. 1.12 的候选

对这两个候选的核对和 1.12 的 API 提案见 `kivi-1.12-roadmap.md`。

- **类别列的特殊值（决定 12）：** 若要让 `summary()` 排除类别列的特殊值组，有两种做法：
  - 给 `summary` 加 `special=` 参数，不改格式；
  - 让 JSON 升到格式 3，在规格中记录类别列的特殊值。这是兼容性上更大的决定。
- **`rule_candidates(include_missing=)`（决定 2）：** 如果用户希望缺失值规则与阈值规则排在同一张候选表里，可以再议。
