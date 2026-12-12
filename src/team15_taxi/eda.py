"""第五步：全年曼哈顿黄色出租车上车量描述统计与时空探索分析。"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluation as base
from .experiments import resolve_peak_hours

ZONE = "LocationID"
TIME = "pickup_hour"
TARGET = "pickup_count"
PEAK_HOURS = (7, 8, 9, 16, 17, 18, 19)


def load_zone_names(path):
    """读取官方区域名称表，并检查区域编号唯一。"""
    zones = pd.read_csv(path)
    required = {ZONE, "Borough", "Zone"}
    if required - set(zones.columns):
        raise ValueError(f"区域对照表缺少字段：{sorted(required - set(zones.columns))}")
    zones[ZONE] = base.integer_values(zones[ZONE], ZONE, positive=True)
    if zones[ZONE].duplicated().any() or not zones["Borough"].eq("Manhattan").all():
        raise ValueError("区域表必须仅包含唯一的 Manhattan 区域编号")
    return zones[[ZONE, "Zone"]].rename(columns={"Zone": "zone_name"})


def prepare(panel_path, zones_path=None):
    """校验完整年度面板，并按任务书固定的统计口径生成分析字段。"""
    panel_path = Path(panel_path)
    panel = base.load_panel(panel_path, ZONE, TIME, TARGET)
    panel["split"] = base.chronological_split(panel, TIME)
    # DST 两个本地钟点无法在不引入时区折叠信息的情况下识别为唯一小时。
    if "dst_affected" in panel:
        panel["dst_affected"] = panel["dst_affected"].astype(str).str.lower().isin(["true", "1"])
    else:
        panel["dst_affected"] = panel[TIME].isin(base.dst_labels())
    panel["holiday"] = panel[TIME].dt.date.isin(base.holiday_dates())
    panel["day_type"] = np.select(
        [panel["holiday"], panel[TIME].dt.day_of_week.ge(5)],
        ["Federal holiday", "Weekend"],
        default="Weekday",
    )
    panel["dow"] = panel[TIME].dt.day_of_week
    panel["month"] = panel[TIME].dt.strftime("%Y-%m")
    panel["hour"] = panel[TIME].dt.hour
    valid = panel[TARGET].notna() & ~panel["dst_affected"]
    if not valid.any():
        raise ValueError("没有可用于描述统计的有效区域—小时目标值")
    train_mask = panel["split"].eq("train") & valid
    peak_hours, peak_audit = resolve_peak_hours(panel, train_mask, PEAK_HOURS)
    panel["peak_flag"] = (
        panel[TIME].dt.day_of_week.lt(5)
        & ~panel["holiday"]
        & panel[TIME].dt.hour.isin(peak_hours)
    )

    if zones_path is None:
        zones_path = panel_path.parent / "manhattan_zones.csv"
    zone_names = load_zone_names(zones_path)
    if set(panel[ZONE].unique()) != set(zone_names[ZONE]):
        raise ValueError("面板区域集合与官方曼哈顿区域对照表不一致")
    panel = panel.merge(zone_names, on=ZONE, how="left", validate="many_to_one")
    return panel, valid, peak_hours, peak_audit


def summarize(panel, valid):
    """计算整体、区域、时段、星期类型和月份层面的描述统计。"""
    usable = panel.loc[valid].copy()
    counts = usable[TARGET].astype("int64")
    overall = pd.DataFrame([{
        "valid_zone_hour_rows": len(usable),
        "zone_count": usable[ZONE].nunique(),
        "valid_hour_labels_per_zone": usable.groupby(ZONE)[TIME].nunique().min(),
        "observed_pickups_total": int(counts.sum()),
        "mean_pickups_per_zone_hour": counts.mean(),
        "median_pickups_per_zone_hour": counts.median(),
        "std_pickups_per_zone_hour": counts.std(),
        "max_pickups_per_zone_hour": int(counts.max()),
        "zero_pickup_zone_hour_rows": int(counts.eq(0).sum()),
        "zero_pickup_share": float(counts.eq(0).mean()),
        "peak_zone_hour_share": float(usable["peak_flag"].mean()),
        "dst_rows_excluded": int(panel["dst_affected"].sum()),
    }])
    by_zone = usable.groupby([ZONE, "zone_name"], as_index=False).agg(
        valid_hours=(TIME, "nunique"),
        observed_pickups_total=(TARGET, "sum"),
        mean_pickups_per_hour=(TARGET, "mean"),
        median_pickups_per_hour=(TARGET, "median"),
        std_pickups_per_hour=(TARGET, "std"),
        max_pickups_in_hour=(TARGET, "max"),
        zero_pickup_hours=(TARGET, lambda x: int(x.eq(0).sum())),
    )
    by_zone["zero_pickup_share"] = by_zone["zero_pickup_hours"] / by_zone["valid_hours"]
    by_zone = by_zone.sort_values("mean_pickups_per_hour", ascending=False)

    hourly = usable.groupby("hour", as_index=False).agg(
        zone_hour_rows=(TARGET, "size"),
        mean_pickups_per_zone_hour=(TARGET, "mean"),
        median_pickups_per_zone_hour=(TARGET, "median"),
        total_pickups=(TARGET, "sum"),
    )
    day_hour = usable.groupby(["day_type", "hour"], as_index=False).agg(
        zone_hour_rows=(TARGET, "size"),
        mean_pickups_per_zone_hour=(TARGET, "mean"),
        total_pickups=(TARGET, "sum"),
    )
    monthly = usable.groupby("month", as_index=False).agg(
        zone_hour_rows=(TARGET, "size"),
        observed_pickups_total=(TARGET, "sum"),
        mean_pickups_per_zone_hour=(TARGET, "mean"),
        median_pickups_per_zone_hour=(TARGET, "median"),
    )
    heatmap = usable.groupby(["day_type", "hour"], as_index=False)[TARGET].mean()
    heatmap = heatmap.pivot(index="day_type", columns="hour", values=TARGET).reset_index()
    return {
        "overall": overall,
        "zone": by_zone,
        "hourly": hourly,
        "day_hour": day_hour,
        "monthly": monthly,
        "heatmap": heatmap,
    }


def make_figures(tables, output):
    """按任务书生成四张带单位、图例和来源说明的可复用图表。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 12, "figure.dpi": 120})
    colors = {"Weekday": "#28536B", "Weekend": "#C16A45", "Federal holiday": "#748C83"}
    source = "Source: NYC TLC 2024 Yellow Taxi Trip Data; NYC Taxi Zones."
    made = []

    fig, ax = plt.subplots(figsize=(8, 4.2))
    h = tables["hourly"]
    ax.plot(h["hour"], h["mean_pickups_per_zone_hour"], color="#28536B", marker="o", linewidth=2)
    ax.set(title="Average pickups by local hour", xlabel="Local hour of day", ylabel="Pickups per zone-hour")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(axis="y", alpha=0.22)
    fig.text(0.01, 0.01, source, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output / "Fig1_hourly_profile.png", dpi=220)
    made.append("Fig1_hourly_profile.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    for label in ["Weekday", "Weekend", "Federal holiday"]:
        part = tables["day_hour"].loc[tables["day_hour"]["day_type"].eq(label)]
        if not part.empty:
            ax.plot(part["hour"], part["mean_pickups_per_zone_hour"], label=label,
                    color=colors[label], linewidth=2)
    ax.set(title="Hourly pickups by day type", xlabel="Local hour of day", ylabel="Pickups per zone-hour")
    ax.set_xticks(range(0, 24, 2))
    ax.grid(axis="y", alpha=0.22)
    ax.legend(frameon=False)
    fig.text(0.01, 0.01, source, fontsize=7)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(output / "Fig2_weekday_weekend_profile.png", dpi=220)
    made.append("Fig2_weekday_weekend_profile.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.2))
    month = tables["monthly"]
    ax.plot(month["month"], month["mean_pickups_per_zone_hour"], color="#748C83", marker="o", linewidth=2)
    ax.set(title="Monthly average pickups", xlabel="Month in 2024", ylabel="Pickups per zone-hour")
    ax.tick_params(axis="x", rotation=35)
    ax.grid(axis="y", alpha=0.22)
    fig.text(0.01, 0.01, source, fontsize=7)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(output / "Fig3_monthly_profile.png", dpi=220)
    made.append("Fig3_monthly_profile.png")
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 6.5))
    top = tables["zone"].head(15).sort_values("mean_pickups_per_hour")
    ax.barh(top["zone_name"], top["mean_pickups_per_hour"], color="#28536B")
    ax.set(title="15 highest-demand Manhattan zones", xlabel="Average pickups per valid hour", ylabel="TLC Taxi Zone")
    ax.grid(axis="x", alpha=0.22)
    fig.text(0.01, 0.01, source, fontsize=7)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output / "Fig4_zone_ranking.png", dpi=220)
    made.append("Fig4_zone_ranking.png")
    plt.close(fig)
    return made


def write_findings(tables, output, peak_hours, peak_audit):
    """将主要观察写成可由对应 CSV 复核的简明结果说明。"""
    total = tables["overall"].iloc[0]
    hourly = tables["hourly"].sort_values("mean_pickups_per_zone_hour", ascending=False)
    day_type = tables["day_hour"].groupby("day_type")["mean_pickups_per_zone_hour"].mean().sort_values(ascending=False)
    month = tables["monthly"].sort_values("mean_pickups_per_zone_hour", ascending=False)
    top = tables["zone"].head(5)
    bottom = tables["zone"].tail(5).sort_values("mean_pickups_per_hour")
    high = top.iloc[0]
    low = bottom.iloc[0]
    audit = peak_audit.iloc[0]
    lines = [
        "# RQ1｜曼哈顿黄色出租车上车量时空描述结果",
        "",
        "## 统计范围与口径",
        f"分析覆盖 {int(total.zone_count)} 个官方 Manhattan Taxi Zone；面板中每个有效区域—小时为一个观测，共 {int(total.valid_zone_hour_rows):,} 个有效观测、{int(total.observed_pickups_total):,} 条已记录上车行程。每小时平均值以区域—小时为单位；夏令时特殊标签排除，不把缺失覆盖当作零行程。",
        f"工作日高峰预设小时为 {list(audit['preset_hours'])}；仅使用训练期，最高需求小时为 {list(peak_hours)}，与预设重合 {int(audit['overlap'])} 小时。按预先确定的规则（重合少于 5 小时则采用训练期最高的 7 个小时），本次采用 {list(peak_hours)}。工作日为非联邦节假日的周一至周五；周末按周六、周日识别；联邦节假日单列。", 
        "",
        "## 数据直接支持的发现",
        f"1. 24 小时分布中，区域小时平均上车量最高为 {int(hourly.iloc[0]['hour']):02d}:00（{hourly.iloc[0]['mean_pickups_per_zone_hour']:.2f} 次/区域小时），最低为 {int(hourly.iloc[-1]['hour']):02d}:00（{hourly.iloc[-1]['mean_pickups_per_zone_hour']:.2f} 次/区域小时）。",
        f"2. 按日类型对各小时等权平均后，最高为 {day_type.index[0]}（{day_type.iloc[0]:.2f} 次/区域小时），最低为 {day_type.index[-1]}（{day_type.iloc[-1]:.2f} 次/区域小时）；该比较为描述性结果，不解释为日类型造成的因果影响。",
        f"3. 月均区域小时上车量最高月份为 {month.iloc[0]['month']}（{month.iloc[0]['mean_pickups_per_zone_hour']:.2f} 次），最低月份为 {month.iloc[-1]['month']}（{month.iloc[-1]['mean_pickups_per_zone_hour']:.2f} 次）。同时提供月总量与观测数，避免把月份长度差异误读为需求变化。",
        f"4. 按全年有效小时平均量排名，最高区域为 {high['zone_name']}（LocationID {int(high[ZONE])}，{high['mean_pickups_per_hour']:.2f} 次/小时），最低区域为 {low['zone_name']}（LocationID {int(low[ZONE])}，{low['mean_pickups_per_hour']:.2f} 次/小时）。完整 69 区域统计见 zone_descriptive_statistics.csv。",
        f"5. 有效区域—小时中零上车记录 {int(total.zero_pickup_zone_hour_rows):,} 条，占 {total.zero_pickup_share:.2%}；平均值 {total.mean_pickups_per_zone_hour:.2f}，中位数 {total.median_pickups_per_zone_hour:.2f}，最大值 {int(total.max_pickups_per_zone_hour)}。",
        "",
        "## 解读边界",
        "以上结果描述的是 2024 年 NYC 黄色出租车数据中已记录的曼哈顿上车行程；不代表其他出租车、网约车、公共交通或全部潜在出行需求。区域与时段的差异只能作为关联性描述，不能据此推断原因。数据源完整性仍受 TLC 上游记录与代理覆盖筛查限制。",
        "",
        "## 对应表与图",
        "统计表：descriptive_statistics.csv、zone_descriptive_statistics.csv、hourly_profile.csv、weekday_weekend_profile.csv、monthly_profile.csv、zone_hour_heatmap.csv。",
        "图表：figures/Fig1_hourly_profile.png 至 Fig4_zone_ranking.png。所有表格由同目录的 `team15_taxi.eda` 分析代码生成。",
    ]
    (output / "RQ1_results_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(panel_path, output_dir, zones_path=None):
    """执行 RQ1 分析并写入 CSV、中文结果说明及四张图。"""
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    existing = [path for path in output.iterdir() if path.name != "figures"]
    figures_dir = output / "figures"
    if existing or (figures_dir.exists() and any(figures_dir.iterdir())):
        raise FileExistsError(f"分析输出目录必须为空（可预建空的 figures 子目录）：{output}")
    panel, valid, peak_hours, peak_audit = prepare(panel_path, zones_path)
    tables = summarize(panel, valid)
    tables["overall"].to_csv(output / "descriptive_statistics.csv", index=False)
    tables["zone"].to_csv(output / "zone_descriptive_statistics.csv", index=False)
    tables["hourly"].to_csv(output / "hourly_profile.csv", index=False)
    tables["day_hour"].to_csv(output / "weekday_weekend_profile.csv", index=False)
    tables["monthly"].to_csv(output / "monthly_profile.csv", index=False)
    tables["heatmap"].to_csv(output / "zone_hour_heatmap.csv", index=False)
    figures_dir = output / "figures"
    figures_dir.mkdir(exist_ok=True)
    figures = make_figures(tables, figures_dir)
    write_findings(tables, output, peak_hours, peak_audit)
    peak_audit.to_csv(output / "peak_hour_audit.csv", index=False)
    return {"status": "PASS", "valid_zone_hour_rows": len(panel.loc[valid]),
            "zones": int(panel[ZONE].nunique()), "excluded_dst_rows": int(panel.dst_affected.sum()),
            "peak_hours_used": list(peak_hours), "figures": figures}


def cli(argv=None):
    """命令行接口：对已验证面板运行探索性分析。"""
    parser = argparse.ArgumentParser(description="第五步：描述统计与时空探索分析")
    parser.add_argument("--panel", required=True, help="已验证的完整区域—小时面板 CSV")
    parser.add_argument("--zones", help="曼哈顿官方区域表；默认读取面板同目录文件")
    parser.add_argument("--output-dir", default="results/02_eda", help="新的空结果目录")
    args = parser.parse_args(argv)
    result = run(args.panel, args.output_dir, args.zones)
    print(pd.Series(result).to_json(force_ascii=False, indent=2))
    return 0
