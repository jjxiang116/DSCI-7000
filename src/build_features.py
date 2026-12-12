# -*- coding: utf-8 -*-
"""
build_features.py —— 曼哈顿黄色出租车小时级上车量预测：特征构造脚本

职责：
    把清洗后的「区域—小时面板」加工成建模用的特征矩阵，并严格防止目标泄漏。

设计主线（与特征定义表、理论映射表、方法文档保持一致）：
    - 预测单元：Taxi Zone（LocationID）× 本地小时 t，目标区间 [t, t+1)。
    - 目标变量：pickup_count = y(z, t)，只能通过覆盖筛查得到，t+1 之后才可见。
    - 特征配置：
        F0   = 日历 + 区域
        F1a  = F0 + lag_24、lag_168
        F1b  = F1a + lag_1
        F2   = F1b + 滚动统计
        F2g  = F2 的「留空一小时」版本（整体后移一小时）
    - 防泄漏铁律：
        1) 所有滞后与滚动特征只能引用目标时点之前的有效观测，绝不碰 t 及其之后；
        2) 必须在每个区域内部按时间排序计算，禁止跨区域对齐（不允许 groupby 之外
           的全局 shift）；
        3) 源时刻缺失或被夏令时排除时，派生特征置 NaN，不用 0 或邻域数值填补；
        4) 分组标签（peak_flag / demand_group）的阈值只用训练期数据确定。

输入 / 输出：
    - 输入 CSV 至少包含列：LocationID, pickup_hour, pickup_count, observed_count
    - 输出 CSV 在原列基础上追加所有特征列。

运行示例：
    python build_features.py --input panel.csv --output panel_features.csv
"""

import argparse

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 全局常量：窗口长度与最小样本门槛
# ---------------------------------------------------------------------------
# 滞后阶：1 小时=短期惯性，24 小时=日周期，168 小时=周周期。
LAG_HOURS = [1, 24, 168]
# 滚动窗口长度：24 小时=日窗口，168 小时=周窗口。
# 滚动统计按配置定义：日窗口给均值和标准差，周窗口只给均值。
# 与特征定义表一致：roll_mean_24、roll_std_24、roll_mean_168（没有 roll_std_168）。
ROLL_SPECS = [("roll_mean_24", 24, "mean"), ("roll_std_24", 24, "std"), ("roll_mean_168", 168, "mean")]
ROLL_WINDOWS = [24, 168]
# 每个滚动窗口要求的最少有效观测数；不足则置 NaN（论文中不估具体数值，脚本里写死）。
MIN_PERIODS = {24: 18, 168: 120}

# 美国联邦假日日历（仅用官方日历，不按测试期分布拟合）。
try:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    _CAL = USFederalHolidayCalendar()
    _HOLIDAYS = _CAL.holidays(start="2024-01-01", end="2024-12-31")
except Exception:  # 兜底：日历组件不可用时留空集合，避免脚本直接崩
    _HOLIDAYS = pd.DatetimeIndex([])

# 夏令时特殊小时：春季不存在、秋季重复，既不作为目标也不作为历史来源。
DST_EXCLUDED = {
    pd.Timestamp("2024-03-10 02:00:00"),  # 春季跳时，本地 2 点不存在
    pd.Timestamp("2024-11-03 01:00:00"),  # 秋季重复，本地 1 点出现两次
}


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def parse_panel(df):
    """把原始面板的时间列解析成 datetime，并做基础校验。"""
    df = df.copy()
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])
    need = {"LocationID", "pickup_hour", "pickup_count"}
    missing = need - set(df.columns)
    if missing:
        raise ValueError(f"输入面板缺少必要列：{sorted(missing)}")
    # 同一区域 + 同一小时只能有一行，否则面板重复会导致 shift 错位。
    dup = df.duplicated(subset=["LocationID", "pickup_hour"]).sum()
    if dup:
        raise ValueError(f"检测到 {dup} 条重复的（区域, 小时）记录，请先去重")
    return df.sort_values(["LocationID", "pickup_hour"]).reset_index(drop=True)


def add_calendar_features(df):
    """从 pickup_hour 派生日历特征（F0 的一部分）。

    hour / dow / weekend / holiday 都是日历信息，t 之前已知，可用。
    month 只保留在面板里供切分与审计，不进入模型。
    """
    ts = df["pickup_hour"]
    df["hour"] = ts.dt.hour                      # 0–23 本地钟点
    df["dow"] = ts.dt.day_of_week                 # 周一=0，周日=6
    df["weekend"] = (df["dow"] >= 5).astype(int)  # 周六、周日=1
    df["holiday"] = ts.dt.normalize().isin(_HOLIDAYS).astype(int)
    # month 仅供审计 / 切分，不进特征矩阵；这里只生成列，建模时显式排除。
    df["month"] = ts.dt.month
    return df


def _target_series(df, col="pickup_count"):
    """取目标序列，并把夏令时特殊时刻的值强制置为缺失。

    关键点：特殊小时既不能当评估目标，也不能当滞后 / 滚动的历史来源。
    """
    s = df[col].astype("float64").copy()
    mask = df["pickup_hour"].isin(DST_EXCLUDED)
    s.loc[mask] = np.nan
    return s


def add_lag_features(df, shift=0, prefix=""):
    """在「每个区域内部」按时间平移，构造滞后特征。

    shift=0：主设定，滞后源时刻为 t-1、t-24、t-168；
    shift=1：F2g 留空一小时设定，源时刻整体后移到 t-2、t-25、t-169。

    实现要点：
        - 先 groupby('LocationID')['y']，再 shift(k + shift)，天然限定在区域内，
          杜绝跨区域对齐；
        - 输入用的是 _target_series（特殊小时已置 NaN），因此源时刻不可用时
          shift 结果自然是 NaN，满足「缺失传播」规则。
    """
    y = _target_series(df)
    g = df.groupby("LocationID", sort=False)
    for k in LAG_HOURS:
        # shift 的参数是 (k + shift)：主设定 offset=0 → t-k；F2g offset=1 → t-k-1。
        df[f"{prefix}lag_{k}"] = y.groupby(g.ngroup()).shift(k + shift)
    return df


def add_rolling_features(df, shift=0, prefix=""):
    """在「每个区域内部」构造滚动统计，窗口截止时点受 shift 控制。

    主设定（shift=0）：窗口 [t-w, t-1]，截止 t-1；
    F2g（shift=1）：整体后移一小时，窗口 [t-w-1, t-2]，截止 t-2。

    实现要点：
        - 先按区域 shift(shift) 把序列整体后移，再做 rolling(window).mean/std()；
          rolling 默认包含当前行，后移 1 格后当前行对应的正是 t-1 的值，
          因此窗口恰好止于 t-1（主设定）或 t-2（F2g），不会碰到 t；
        - min_periods 保证有效观测不足时输出 NaN。
    """
    y = _target_series(df)
    g = df.groupby("LocationID", sort=False)
    base = y.groupby(g.ngroup()).shift(shift) if shift else y
    grouped = base.groupby(g.ngroup())

    for name, w, how in ROLL_SPECS:
        mp = MIN_PERIODS[w]
        if how == "mean":
            df[f"{prefix}{name}"] = grouped.transform(
                lambda s, w=w, mp=mp: s.rolling(window=w, min_periods=mp).mean()
            )
        else:
            df[f"{prefix}{name}"] = grouped.transform(
                lambda s, w=w, mp=mp: s.rolling(window=w, min_periods=mp).std()
            )
    return df


def add_grouping_labels(df, train_mask):
    """构造只用于评价的分组标签：peak_flag 与 demand_group。

    - peak_flag：把训练期各本地小时的「全区域合计上车量」排序，排名靠前的一部分
      （默认前 1/3）小时定为高峰，记 1，其余记 0。
    - demand_group：按训练期各 Taxi Zone 的小时平均上车量排序，用中位数分成 high / low。

    防泄漏要点：阈值只能用 train_mask 圈出的训练期数据计算，验证期、测试期
    不参与阈值确定；这两个标签只用于分组评价，不进入模型特征矩阵。
    """
    train = df.loc[train_mask]

    # 高峰小时：训练期按 hour 汇总的全区域上车量，取前 1/3 的小时为高峰。
    hour_mean = train.groupby("hour")["pickup_count"].mean()
    n_peak = max(1, int(np.ceil(len(hour_mean) / 3)))
    peak_hours = set(hour_mean.nlargest(n_peak).index)
    df["peak_flag"] = df["hour"].isin(peak_hours).astype(int)

    # 需求等级：训练期每个区域小时上车量的均值，用中位数二分。
    zone_mean = train.groupby("LocationID")["pickup_count"].mean()
    med = zone_mean.median()
    df["demand_group"] = np.where(
        df["LocationID"].map(zone_mean) >= med, "high", "low"
    )
    return df


# ---------------------------------------------------------------------------
# 特征配置：列出每套配置实际使用的特征列
# ---------------------------------------------------------------------------
F0_COLS = ["hour", "dow", "weekend", "holiday"]  # LocationID 独热单独处理
LAG_COLS = [f"lag_{k}" for k in LAG_HOURS]
ROLL_COLS = [name for name, _, _ in ROLL_SPECS]

FEATURE_CONFIGS = {
    "F0": F0_COLS,
    "F1a": F0_COLS + ["lag_24", "lag_168"],
    "F1b": F0_COLS + ["lag_24", "lag_168", "lag_1"],
    "F2": F0_COLS + LAG_COLS + ROLL_COLS,
    # F2g 用带 g_ 前缀的滞后 / 滚动列，日历与区域部分同 F2。
    "F2g": F0_COLS + [f"g_{c}" for c in LAG_COLS + ROLL_COLS],
}

# 显式排除项：这些列永远不进模型，避免时间记忆泄漏或目标泄漏。
EXCLUDED_COLS = {"month", "pickup_count", "observed_count", "pickup_hour"}


def get_feature_columns(config):
    """按配置名返回可直接喂给模型的特征列（含 LocationID 独热的占位说明）。"""
    if config not in FEATURE_CONFIGS:
        raise KeyError(f"未知配置 {config}，可选：{list(FEATURE_CONFIGS)}")
    cols = [c for c in FEATURE_CONFIGS[config] if c not in EXCLUDED_COLS]
    # 区域独热编码在建模阶段用 pd.get_dummies(LocationID) 生成，作为整体特征组纳入。
    return cols


def build(input_path, output_path):
    """端到端执行特征构造，并把结果写到 output_path。"""
    df = parse_panel(pd.read_csv(input_path))
    df = add_calendar_features(df)

    # 主设定：滞后 / 滚动特征截止 t-1。
    df = add_lag_features(df, shift=0)
    df = add_rolling_features(df, shift=0)

    # F2g 敏感性设定：整体后移一小时，源时刻 t-2 / t-25 / t-169，窗口截止 t-2。
    df = add_lag_features(df, shift=1, prefix="g_")
    df = add_rolling_features(df, shift=1, prefix="g_")

    # 分组标签：阈值只用训练期（1–9 月）数据确定。
    train_mask = df["pickup_hour"] < pd.Timestamp("2024-10-01")
    df = add_grouping_labels(df, train_mask)

    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"特征构造完成：{len(df)} 行，已保存到 {output_path}")

    # 打印各配置的特征列，便于和论文、代码三方核对。
    for name in FEATURE_CONFIGS:
        print(f"  {name}: {get_feature_columns(name)}")
    return df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="构造出租车预测特征（含防泄漏约束）")
    parser.add_argument("--input", required=True, help="清洗后的区域—小时面板 CSV")
    parser.add_argument("--output", required=True, help="带特征的面板输出 CSV")
    args = parser.parse_args()
    build(args.input, args.output)
