# -*- coding: utf-8 -*-
"""
02_spatial_temporal_agg.py
团队第15组 导论1.3配套脚本（成员B 许懿）

功能：
1. 构建“出租车分区 × 全年小时”的完整时空网格，聚合小时级上车量；
2. 用 fillna(0) 区分“该小时该分区确实无上车”与“数据缺失”；
3. 生成 hour / weekday / month / is_weekend 基础时间特征；
4. 输出描述性统计，支撑 RQ1 的时空分布分析。
"""

import numpy as np
import pandas as pd

try:
    import geopandas as gpd
except ImportError:  # 允许在无 geopandas 的环境下导入本模块进行单元测试
    gpd = None


def build_full_space_time_grid(manhattan_trip_df, zones_gdf=None, zone_ids=None, year=2024):
    """
    构建曼哈顿 Taxi Zone 与全年小时完整时空网格。

    :param manhattan_trip_df: 已完成清洗的曼哈顿行程数据，需含 LocationID 与 tpep_pickup_datetime
    :param zones_gdf: Taxi Zones 空间表（含 Borough 字段），与 zone_ids 二选一
    :param zone_ids: 直接传入曼哈顿分区 ID 列表，便于无空间表时复用
    :param year: 目标年份，默认 2024
    :return: agg_df，字段为 LocationID, datetime_hour, pickup_count, hour, weekday, month, is_weekend
    """
    if zone_ids is None:
        if zones_gdf is None:
            raise ValueError('zones_gdf 与 zone_ids 至少提供一个')
        zone_ids = zones_gdf.loc[zones_gdf['Borough'] == 'Manhattan', 'LocationID'].unique()
    zone_ids = np.sort(np.asarray(zone_ids))

    # 全年逐小时时间索引（2024 为闰年，共 8784 小时）
    all_hours = pd.date_range(
        start=pd.Timestamp(f'{year}-01-01 00:00:00'),
        end=pd.Timestamp(f'{year}-12-31 23:00:00'),
        freq='h',
    )

    grid = pd.MultiIndex.from_product(
        [zone_ids, all_hours], names=['LocationID', 'datetime_hour']
    ).to_frame(index=False)

    # 行程数据按小时聚合
    trip = manhattan_trip_df.copy()
    trip['datetime_hour'] = pd.to_datetime(trip['tpep_pickup_datetime']).dt.floor('h')
    trip_agg = (
        trip.groupby(['LocationID', 'datetime_hour'])
        .size()
        .reset_index(name='pickup_count')
    )

    # 左连接完整网格：缺失即该时段该分区无上车记录，按 0 处理
    agg_df = grid.merge(trip_agg, how='left', on=['LocationID', 'datetime_hour'])
    agg_df['pickup_count'] = agg_df['pickup_count'].fillna(0).astype(int)

    # 基础时间特征
    agg_df['hour'] = agg_df['datetime_hour'].dt.hour
    agg_df['weekday'] = agg_df['datetime_hour'].dt.weekday
    agg_df['month'] = agg_df['datetime_hour'].dt.month
    agg_df['is_weekend'] = (agg_df['weekday'] >= 5).astype(int)

    return agg_df.sort_values(['LocationID', 'datetime_hour']).reset_index(drop=True)


def descriptive_stat(agg_df):
    """输出整体、周末/工作日、小时、月度的上车量描述统计，用于 RQ1 描述性分析。"""
    print('==== 整体上车量统计 ====')
    print(agg_df['pickup_count'].describe())

    print('\n==== 按工作日/周末统计 ====')
    print(agg_df.groupby('is_weekend')['pickup_count'].agg(['mean', 'median', 'std', 'sum']))

    print('\n==== 按小时统计（全样本均值）====')
    print(agg_df.groupby('hour')['pickup_count'].agg(['mean', 'median']))

    print('\n==== 按月统计 ====')
    print(agg_df.groupby('month')['pickup_count'].agg(['mean', 'median']))

    print('\n==== 分区需求等级（按平均上车量排序）====')
    zone_rank = (
        agg_df.groupby('LocationID')['pickup_count']
        .mean()
        .sort_values(ascending=False)
        .reset_index(name='mean_pickup')
    )
    print(zone_rank.head(10))
    print('...')
    print(zone_rank.tail(10))
    return zone_rank


if __name__ == '__main__':
    # 正式运行由主管线传入数据路径，此处仅示意调用方式
    # trips = pd.read_parquet('./data/cleaned_manhattan_tlc_2024.parquet')
    # zones = gpd.read_file('./data/taxi_zones/taxi_zones.shp')
    # agg = build_full_space_time_grid(trips, zones_gdf=zones, year=2024)
    # descriptive_stat(agg)
    pass
