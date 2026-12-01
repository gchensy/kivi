# 旧版工具的复核记录

kivi 0.3 起重写了 0.2.x 的工具，而不是照搬代码。每个重写的工具在合入前都对照旧版的输出或一个参考实现复核过。和旧版的差异列在 `docs/release/migration.rst`，这里记录复核本身。这些记录原先写在 CLAUDE.md，2026-12-01 精简 CLAUDE.md 时移到这里。

- **CSI：** 对照 `evaluate/csi.py`。
- **账龄表：** 对照 `VintagePd`。
- **Best-KS：** 对照重新运行的 `KSBins`。凡是 `KSBins` 不崩溃的地方，`ks_edges` 的 IV 都与它持平或更高。
- **AHP 几何权重：** 对照 `ahp.py`，误差在 1e-16 以内。旧版在 Saaty 学校矩阵上给出 λ 7.4078、CR 0.2271；按旧版估计 λ 的方法计算，可以复现这两个值，而精确特征值为 7.4199。
- **`vif_filter` 和 `selection_path`：** 在 bank 的 WOE 数据上对照 `VIF.LowVIFFeatures` 和 `StepWise`。最大 p 值最多相差 1.6e-12，AUC 最多相差 2.7e-7。剔除结果有不同，原因只有两处：旧版的 VIF 不含截距，以及旧版用最小和规则做取舍。
- **`woe_trend`：** 在 20,000 个不含相等值的随机序列上，与旧版 `monotony` 的标签一一对应。旧版把相等算作上升，所以比对只用不含相等值的序列。

移植其他旧版工具时，先在固定的参考样本上做同样的对照。`tests/test_reference.py` 在 CI 中持续把 kivi 与 scikit-learn、SciPy 和 statsmodels 对照。
