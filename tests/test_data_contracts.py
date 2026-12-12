import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from team15_taxi.evaluation import attach_predictions, evaluate, integer_values, load_panel, skill_score
from team15_taxi.experiments import (
    T, Y, Z, build_features, resolve_peak_hours, table_stability, table_zone_errors,
)


class DataContractTests(unittest.TestCase):
    def make_csv(self, content):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        path = Path(temp_dir.name) / "panel.csv"
        path.write_text(content, encoding="utf-8")
        return path

    def test_unrelated_source_is_rejected_from_header_only(self):
        path = self.make_csv(
            "Active,Vehicle License Number,Name,Vehicle VIN Number\n"
            "YES,123,Example,NOT_A_PANEL_ROW\n"
        )
        with self.assertRaisesRegex(ValueError, "缺少必需字段"):
            load_panel(path, "LocationID", "pickup_hour", "pickup_count")

    def test_zone_identifier_must_be_positive_integer(self):
        with self.assertRaisesRegex(ValueError, "正整数"):
            integer_values(pd.Series([1.5]), "LocationID", positive=True)
        with self.assertRaisesRegex(ValueError, "正整数"):
            integer_values(pd.Series([0]), "LocationID", positive=True)

    def test_fractional_pickup_count_is_rejected(self):
        path = self.make_csv(
            "LocationID,pickup_hour,pickup_count\n"
            "1,2024-01-01 00:00:00,1.5\n"
        )
        with self.assertRaisesRegex(ValueError, "非负整数"):
            load_panel(path, "LocationID", "pickup_hour", "pickup_count")

    def test_negative_external_prediction_is_rejected(self):
        path = self.make_csv(
            "LocationID,pickup_hour,pred_rf\n"
            "1,2024-01-01 00:00:00,-0.5\n"
        )
        panel_keys = pd.DataFrame({
            "LocationID": pd.Series(dtype="int64"),
            "pickup_hour": pd.Series(dtype="datetime64[ns]"),
        })
        with self.assertRaisesRegex(ValueError, "非负有限数值"):
            attach_predictions(panel_keys, [path], "LocationID", "pickup_hour")

    def test_evaluation_keeps_missing_group_labels_in_unassigned_bucket(self):
        frame = pd.DataFrame({
            "split": ["test", "test", "test"],
            "eligible": [True, True, True],
            "pickup_count": [2.0, 4.0, 3.0],
            "naive_ref": [1.0, 4.0, 2.0],
            "model": [2.0, 2.0, 1.0],
            "demand_group": ["low", None, "high"],
        })
        result = evaluate(
            frame, "pickup_count", ["naive_ref", "model"], ["test"],
            groupings=["all", "demand_group"], reference="naive_ref",
        )
        grouped = result[result.grouping.eq("demand_group")]
        self.assertEqual(grouped.n.groupby(grouped.model).sum().to_dict(), {"model": 3, "naive_ref": 3})
        missing = grouped[grouped.group.eq("unassigned")]
        self.assertEqual(missing.n.unique().tolist(), [1])

    def test_zero_reference_skill_is_nan_without_runtime_warning(self):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", RuntimeWarning)
            result = skill_score([0.0, 1.0], [0.0, 0.0])
        self.assertTrue(np.isnan(result).all())
        self.assertFalse(any(issubclass(w.category, RuntimeWarning) for w in caught))

    def test_stability_table_handles_zero_error_reference(self):
        hours = pd.date_range("2024-01-01", periods=21 * 24, freq="h")
        frame = pd.DataFrame({
            Z: 1,
            T: hours,
            Y: 10,
            "naive_168h": 10,
            "rf_F2": 10,
        })
        _, summary = table_stability(
            frame,
            ["rf_F2"],
            ["naive_168h"],
            {("rf_F2", "naive_168h"): np.nan},
        )
        self.assertEqual(len(summary), 1)
        self.assertTrue(np.isnan(summary.loc[0, "rel_min"]))
        self.assertFalse(summary.loc[0, "stable"])

    def test_peak_hours_switch_only_from_training_profile_when_preset_overlap_is_low(self):
        hours = pd.date_range("2024-01-01", periods=24 * 14, freq="h")
        frame = pd.DataFrame({
            T: hours,
            Y: np.where(hours.hour.isin(range(15, 22)), 100, 1),
            "dow": hours.day_of_week,
            "hour": hours.hour,
            "holiday": 0,
        })
        selected, audit = resolve_peak_hours(
            frame, pd.Series(True, index=frame.index), (7, 8, 9, 16, 17, 18, 19)
        )
        self.assertEqual(selected, (15, 16, 17, 18, 19, 20, 21))
        self.assertEqual(int(audit.loc[0, "overlap"]), 4)
        self.assertFalse(bool(audit.loc[0, "keep_preset"]))

    def test_lagged_and_rolling_features_do_not_read_target_or_future(self):
        hours = pd.date_range("2024-01-01", periods=220, freq="h")
        original = pd.DataFrame({Z: 1, T: hours, Y: np.arange(len(hours), dtype="int64")})
        changed = original.copy()
        changed.loc[200:, Y] += 10000
        usable = pd.Series(True, index=original.index)
        before = build_features(original, usable)
        after = build_features(changed, usable)
        target_hour = hours[200]
        feature_columns = ["lag_1", "lag_24", "lag_168", "roll_mean_24", "roll_std_24", "roll_mean_168"]
        a = before.loc[before[T].eq(target_hour), feature_columns].to_numpy()
        b = after.loc[after[T].eq(target_hour), feature_columns].to_numpy()
        np.testing.assert_allclose(a, b)
        self.assertEqual(before.loc[before[T].eq(target_hour), "lag_1"].iloc[0], 199)
        self.assertEqual(before.loc[before[T].eq(target_hour), "lag_24"].iloc[0], 176)


if __name__ == "__main__":
    unittest.main()
