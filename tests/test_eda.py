import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from team15_taxi.eda import run


class ExploratoryAnalysisTests(unittest.TestCase):
    def test_full_year_panel_writes_required_tables_and_figures(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            times = pd.date_range("2024-01-01", "2024-12-31 23:00:00", freq="h")
            dst_hours = {pd.Timestamp("2024-03-10 02:00:00"), pd.Timestamp("2024-11-03 01:00:00")}
            values = np.array([np.nan if t in dst_hours else float(t.hour + 1) for t in times])
            panel = pd.DataFrame({
                "LocationID": 1,
                "pickup_hour": times,
                "pickup_count": values,
                "dst_affected": [t in dst_hours for t in times],
            })
            panel_path = root / "zone_hour_panel.csv"
            panel.to_csv(panel_path, index=False)
            pd.DataFrame({"LocationID": [1], "Borough": ["Manhattan"], "Zone": ["Test Zone"]}).to_csv(
                root / "manhattan_zones.csv", index=False
            )

            result = run(panel_path, root / "eda")

            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["zones"], 1)
            self.assertEqual(result["valid_zone_hour_rows"], 8782)
            self.assertEqual(len(result["figures"]), 4)
            self.assertTrue((root / "eda" / "RQ1_results_zh.md").is_file())
            self.assertEqual(len(list((root / "eda" / "figures").glob("*.png"))), 4)

    def test_zone_error_table_keeps_all_zones_for_every_method(self):
        from team15_taxi.experiments import table_zone_errors

        frame = pd.DataFrame({
            "LocationID": [1, 1, 2, 2],
            "pickup_count": [2.0, 4.0, 5.0, 7.0],
            "model_a": [1.0, 5.0, 5.0, 7.0],
        })
        result = table_zone_errors(frame, ["model_a"])

        self.assertEqual(result.LocationID.nunique(), 2)
        self.assertEqual(len(result), 2)
        self.assertEqual(result.n.tolist(), [2, 2])
        self.assertEqual(result.MAE_rank_within_model.tolist(), [1, 2])


if __name__ == "__main__":
    unittest.main()
