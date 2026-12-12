# -*- coding: utf-8 -*-
"""
build_features.py —— 曼哈顿黄色出租车小时级上车量预测：特征构造脚本

职责：
    把清洗后的「区域—小时面板」加工成建模用的特征矩阵，并严格防止目标泄漏。

设计主线：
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
        2) 必须在每个区域内部按时间排序计算，禁止跨区域对齐；
        3) 源时刻缺失或被夏令时排除时，派生特征置 NaN，不用 0 或邻域数值填补；
        4) 分组标签（peak_flag / demand_group）的阈值只用训练期数据确定。

输入 / 输出：
    - 输入 CSV 至少包含列：LocationID, pickup_hour, pickup_count
    - 输出 CSV 在原列基础上追加所有特征列。

直接运行：
    python build_features.py
"""

import numpy as np
import pandas as pd

# ===========================================================================
# ★★★ 用户配置区：修改这两个路径即可 ★★★
# ===========================================================================
INPUT_PATH = "panel.csv"              # 输入：清洗后的区域—小时面板
OUTPUT_PATH = "panel_features.csv"    # 输出：带特征的面板

# ===========================================================================
# 全局常量
# ===========================================================================

# 滞后阶数（单位：小时）
#   1   → 短期惯性（上一小时）
#   24  → 日周期（昨天同一时刻）
#   168 → 周周期（上周同一时刻）
LAG_HOURS = [1, 24, 168]

# 滚动统计规格：(列名, 窗口长度, 聚合方式)
#   日窗口(24)：均值 + 标准差
#   周窗口(168)：仅均值
ROLL_SPECS = [
    ("roll_mean_24", 24, "mean"),
    ("roll_std_24", 24, "std"),
    ("roll_mean_168", 168, "mean"),
]

# 每个滚动窗口要求的最少有效观测数；不足则输出 NaN
MIN_PERIODS = {24: 18, 168: 120}

# 美国联邦假日日历（2024 年）
# 若 pandas 版本不支持或导入失败，则降级为空集合，不影响脚本运行
try:
    from pandas.tseries.holiday import USFederalHolidayCalendar
    _CAL = USFederalHolidayCalendar()
    _HOLIDAYS = _CAL.holidays(start="2024-01-01", end="2024-12-31")
except Exception:
    _HOLIDAYS = pd.DatetimeIndex([])

# 夏令时特殊小时（2024 年，美东时区）
#   春季：2024-03-10 02:00 不存在（时钟从 2:00 跳到 3:00）
#   秋季：2024-11-03 01:00 出现两次（时钟从 2:00 回拨到 1:00）
# 这些时刻既不作为预测目标，也不作为历史来源
DST_EXCLUDED = {
    pd.Timestamp("2024-03-10 02:00:00"),
    pd.Timestamp("2024-11-03 01:00:00"),
}

# 训练期截止时刻（用于分组标签阈值确定，防止验证/测试期信息泄漏）
TRAIN_CUTOFF = pd.Timestamp("2024-10-01")


# ===========================================================================
# 基础工具函数
# ===========================================================================

def parse_panel(df: pd.DataFrame) -> pd.DataFrame:
    """解析原始面板：转换时间列、校验必要列、去重检查、排序。

    Parameters
    ----------
    df : 原始 DataFrame，至少包含 LocationID, pickup_hour, pickup_count

    Returns
    -------
    清洗后的 DataFrame，按 (LocationID, pickup_hour) 升序排列

    Raises
    ------
    ValueError : 缺少必要列或存在重复记录时抛出
    """
    df = df.copy()

    # 将时间列转为 datetime 类型
    df["pickup_hour"] = pd.to_datetime(df["pickup_hour"])

    # 校验必要列是否存在
    required_cols = {"LocationID", "pickup_hour", "pickup_count"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"输入面板缺少必要列：{sorted(missing)}")

    # 检查是否存在重复的（区域, 小时）记录
    dup_count = df.duplicated(subset=["LocationID", "pickup_hour"]).sum()
    if dup_count > 0:
        raise ValueError(
            f"检测到 {dup_count} 条重复的（区域, 小时）记录，请先去重"
        )

    # 按区域 + 时间排序，确保后续 groupby + shift 的正确性
    df = df.sort_values(["LocationID", "pickup_hour"]).reset_index(drop=True)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """从 pickup_hour 派生日历特征（F0 的一部分）。

    生成的列：
        hour    : 0–23 本地钟点
        dow     : 星期几（周一=0，周日=6）
        weekend : 是否周末（周六/周日=1）
        holiday : 是否美国联邦假日（1/0）
        month   : 月份（仅供审计/切分，不进入模型特征）

    注意：日历信息在 t 时刻之前已知，不构成泄漏。
    """
    ts = df["pickup_hour"]

    df["hour"] = ts.dt.hour                          # 本地钟点 0–23
    df["dow"] = ts.dt.day_of_week                    # 周一=0，周日=6
    df["weekend"] = (df["dow"] >= 5).astype(int)     # 周六(5)、周日(6) → 1
    df["holiday"] = ts.dt.normalize().isin(_HOLIDAYS).astype(int)  # 是否假日
    df["month"] = ts.dt.month                        # 仅供审计，不进模型

    return df


def _target_series(df: pd.DataFrame, col: str = "pickup_count") -> pd.Series:
    """提取目标序列，并将夏令时特殊时刻的值强制置为 NaN。

    目的：特殊小时既不能当评估目标，也不能当滞后/滚动的历史来源。
    """
    s = df[col].astype("float64").copy()
    # 将夏令时特殊时刻的目标值置为缺失
    mask = df["pickup_hour"].isin(DST_EXCLUDED)
    s.loc[mask] = np.nan
    return s


# ===========================================================================
# 滞后特征
# ===========================================================================

def add_lag_features(
    df: pd.DataFrame,
    extra_shift: int = 0,
    prefix: str = ""
) -> pd.DataFrame:
    """在每个区域内部按时间平移，构造滞后特征。

    Parameters
    ----------
    df : 面板 DataFrame
    extra_shift : 额外后移量
        0 → 主设定，滞后源时刻为 t-1、t-24、t-168
        1 → F2g 设定，源时刻整体后移到 t-2、t-25、t-169
    prefix : 列名前缀（F2g 用 "g_"）

    防泄漏说明：
        - groupby('LocationID') 后再 shift，天然限定在区域内，杜绝跨区域对齐
        - 输入使用 _target_series（特殊小时已置 NaN），源时刻不可用时
          shift 结果自然是 NaN，满足「缺失传播」规则
        - lag_k 取的是 t-k 时刻的值，严格在 t 之前，无泄漏
    """
    y = _target_series(df)
    group_ids = df.groupby("LocationID", sort=False).ngroup()

    for k in LAG_HOURS:
        # shift(k + extra_shift)：
        #   主设定 extra_shift=0 → 取 t-k
        #   F2g   extra_shift=1 → 取 t-k-1
        col_name = f"{prefix}lag_{k}"
        df[col_name] = y.groupby(group_ids).shift(k + extra_shift)

    return df


# ===========================================================================
# 滚动统计特征
# ===========================================================================

def add_rolling_features(
    df: pd.DataFrame,
    extra_shift: int = 0,
    prefix: str = ""
) -> pd.DataFrame:
    """在每个区域内部构造滚动统计特征。

    Parameters
    ----------
    df : 面板 DataFrame
    extra_shift : 额外后移量
        0 → 主设定，窗口为 [t-w, t-1]（截止 t-1，不含 t）
        1 → F2g 设定，窗口为 [t-w-1, t-2]（截止 t-2）
    prefix : 列名前缀（F2g 用 "g_"）

    防泄漏关键：
        pandas 的 rolling(window=w) 默认包含当前行。
        因此必须先对序列做 shift(1 + extra_shift)，使得：
          - 主设定：当前行对应 t-1 的值，窗口 [t-w, t-1]，不含 t ✓
          - F2g：当前行对应 t-2 的值，窗口 [t-w-1, t-2]，不含 t ✓
    """
    y = _target_series(df)
    group_ids = df.groupby("LocationID", sort=False).ngroup()

    # 关键：无论 extra_shift 是多少，都至少后移 1 格以排除当前时刻 t
    # 这样 rolling 窗口包含的最后一行是 t-1（主设定）或 t-2（F2g）
    base = y.groupby(group_ids).shift(1 + extra_shift)

    for name, window, how in ROLL_SPECS:
        min_p = MIN_PERIODS[window]
        col_name = f"{prefix}{name}"

        if how == "mean":
            df[col_name] = base.groupby(group_ids).transform(
                lambda s, w=window, mp=min_p: s.rolling(window=w, min_periods=mp).mean()
            )
        elif how == "std":
            df[col_name] = base.groupby(group_ids).transform(
                lambda s, w=window, mp=min_p: s.rolling(window=w, min_periods=mp).std()
            )

    return df


# ===========================================================================
# 分组标签（仅用于分组评价，不进入模型）
# ===========================================================================

def add_grouping_labels(df: pd.DataFrame, train_mask: pd.Series) -> pd.DataFrame:
    """构造分组评价标签：peak_flag 与 demand_group。

    Parameters
    ----------
    df : 面板 DataFrame
    train_mask : 布尔 Series，标记训练期行

    防泄漏要点：
        阈值只用 train_mask 圈出的训练期数据计算，
        验证期、测试期不参与阈值确定。
    """
    train = df.loc[train_mask]

    # --- peak_flag：高峰小时标记 ---
    # 训练期按 hour 汇总全区域平均上车量，取前 1/3 的小时为高峰
    hour_mean = train.groupby("hour")["pickup_count"].mean()
    n_peak = max(1, int(np.ceil(len(hour_mean) / 3)))
    peak_hours = set(hour_mean.nlargest(n_peak).index)
    df["peak_flag"] = df["hour"].isin(peak_hours).astype(int)

    # --- demand_group：需求等级 ---
    # 训练期每个区域的小时平均上车量，用中位数二分为 high / low
    zone_mean = train.groupby("LocationID")["pickup_count"].mean()
    median_val = zone_mean.median()
    df["demand_group"] = np.where(
        df["LocationID"].map(zone_mean) >= median_val, "high", "low"
    )

    return df


# ===========================================================================
# 特征配置定义
# ===========================================================================

# 各配置使用的日历特征列
F0_COLS = ["hour", "dow", "weekend", "holiday"]

# 滞后特征列名
LAG_COLS = [f"lag_{k}" for k in LAG_HOURS]

# 滚动特征列名
ROLL_COLS = [name for name, _, _ in ROLL_SPECS]

# 特征配置字典：配置名 → 特征列列表
FEATURE_CONFIGS = {
    "F0": F0_COLS,
    "F1a": F0_COLS + ["lag_24", "lag_168"],
    "F1b": F0_COLS + ["lag_24", "lag_168", "lag_1"],
    "F2": F0_COLS + LAG_COLS + ROLL_COLS,
    # F2g 使用带 g_ 前缀的滞后/滚动列，日历部分与 F2 相同
    "F2g": F0_COLS + [f"g_{c}" for c in LAG_COLS + ROLL_COLS],
}

# 显式排除列：永远不进入模型，避免时间记忆泄漏或目标泄漏
EXCLUDED_COLS = {"month", "pickup_count", "observed_count", "pickup_hour"}


def get_feature_columns(config: str) -> list:
    """按配置名返回可直接喂给模型的特征列。

    注意：LocationID 的独热编码在建模阶段用 pd.get_dummies 生成，
    此处不包含。
    """
    if config not in FEATURE_CONFIGS:
        raise KeyError(f"未知配置 '{config}'，可选：{list(FEATURE_CONFIGS.keys())}")
    cols = [c for c in FEATURE_CONFIGS[config] if c not in EXCLUDED_COLS]
    return cols


# ===========================================================================
# 主流程
# ===========================================================================

def build(input_path: str, output_path: str) -> pd.DataFrame:
    """端到端执行特征构造，并把结果写到 output_path。

    流程：
        1. 读取并校验输入面板
        2. 添加日历特征
        3. 添加主设定滞后特征（截止 t-1）
        4. 添加主设定滚动特征（窗口截止 t-1）
        5. 添加 F2g 滞后特征（截止 t-2）
        6. 添加 F2g 滚动特征（窗口截止 t-2）
        7. 添加分组评价标签（阈值仅用训练期）
        8. 写出结果
    """
    # 第 1 步：读取并校验
    print(f"[1/8] 读取输入文件：{input_path}")
    df = parse_panel(pd.read_csv(input_path))
    print(f"       共 {len(df)} 行，{df['LocationID'].nunique()} 个区域")

    # 第 2 步：日历特征
    print("[2/8] 添加日历特征（hour, dow, weekend, holiday, month）")
    df = add_calendar_features(df)

    # 第 3 步：主设定滞后特征
    print("[3/8] 添加主设定滞后特征（lag_1, lag_24, lag_168）")
    df = add_lag_features(df, extra_shift=0, prefix="")

    # 第 4 步：主设定滚动特征
    print("[4/8] 添加主设定滚动特征（roll_mean_24, roll_std_24, roll_mean_168）")
    df = add_rolling_features(df, extra_shift=0, prefix="")

    # 第 5 步：F2g 滞后特征（整体后移一小时）
    print("[5/8] 添加 F2g 滞后特征（g_lag_1, g_lag_24, g_lag_168）")
    df = add_lag_features(df, extra_shift=1, prefix="g_")

    # 第 6 步：F2g 滚动特征（整体后移一小时）
    print("[6/8] 添加 F2g 滚动特征（g_roll_mean_24, g_roll_std_24, g_roll_mean_168）")
    df = add_rolling_features(df, extra_shift=1, prefix="g_")

    # 第 7 步：分组评价标签
    print("[7/8] 添加分组标签（peak_flag, demand_group），阈值仅用训练期")
    train_mask = df["pickup_hour"] < TRAIN_CUTOFF
    df = add_grouping_labels(df, train_mask)

    # 第 8 步：写出结果
    print(f"[8/8] 写出结果到：{output_path}")
    df.to_csv(output_path, index=False, encoding="utf-8-sig")
    print(f"       特征构造完成：{len(df)} 行 × {len(df.columns)} 列")

    # 打印各配置的特征列，便于核对
    print("\n各配置特征列：")
    for name in FEATURE_CONFIGS:
        print(f"  {name}: {get_feature_columns(name)}")

    return df


# ===========================================================================
# 直接运行入口
# ===========================================================================

if __name__ == "__main__":
    # ★ 如需修改路径，直接改文件顶部的 INPUT_PATH 和 OUTPUT_PATH 即可 ★
    build(INPUT_PATH, OUTPUT_PATH)
