"""管线逐环节计时基线的单元测试（合成帧，小参数）。

跑法（仓库根目录）：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from pipeline_timing import (  # noqa: E402
    STAGES,
    generate_frames,
    make_timestamps,
    run_pipeline,
    stage_align,
    stage_extract,
)


class TestGenerateFrames(unittest.TestCase):
    def test_deterministic_same_seed(self) -> None:
        a = generate_frames(10, 64, 64, seed=7)
        b = generate_frames(10, 64, 64, seed=7)
        self.assertEqual(a.shape, (10, 64, 64, 3))
        self.assertEqual(a.dtype, np.uint8)
        self.assertTrue(np.array_equal(a, b), "同种子须逐元素一致")

    def test_different_seed_differs(self) -> None:
        a = generate_frames(5, 32, 32, seed=1)
        b = generate_frames(5, 32, 32, seed=2)
        self.assertFalse(np.array_equal(a, b), "不同种子须不同")


class TestAlignMissing(unittest.TestCase):
    def test_human_made_missing_reported(self) -> None:
        # 本体时间戳人为删掉第 2、5 帧（下标为全局帧号），对齐须报缺 2 个、成功率 0.6
        frames = generate_frames(10, 32, 32, seed=0)
        indices, _ = stage_extract(frames, stride=2)  # 0,2,4,6,8
        ts = make_timestamps(10, fps=10.0)
        proprio_ts = ts[[i for i in range(10) if i not in (2, 6)]]
        res = stage_align(indices, ts[indices], proprio_ts)
        self.assertEqual(res["n_selected"], 5)
        self.assertEqual(res["n_missing"], 2)
        self.assertEqual(sorted(res["missing_frame_indices"]), [2, 6])
        self.assertAlmostEqual(res["success_rate"], 0.6)

    def test_full_alignment_no_missing(self) -> None:
        frames = generate_frames(20, 32, 32, seed=3)
        indices, _ = stage_extract(frames, stride=2)
        ts = make_timestamps(20, fps=30.0)
        res = stage_align(indices, ts[indices], ts)
        self.assertEqual(res["n_missing"], 0)
        self.assertEqual(res["success_rate"], 1.0)


class TestTimingTable(unittest.TestCase):
    def test_table_complete_and_shares_sum_100(self) -> None:
        report = run_pipeline(n_traj=2, frames_per_traj=20, seed=0, reps=3,
                              frame_size=32, target_size=16)
        self.assertTrue(report["synthetic"])
        for stage in STAGES:
            info = report["stages"][stage]
            self.assertGreaterEqual(info["median_s"], 0.0, stage)
            self.assertIn("peak_mem_mb_tracemalloc", info, stage)
            self.assertIn("share_pct", info, stage)
        total_share = sum(report["stages"][s]["share_pct"] for s in STAGES)
        self.assertAlmostEqual(total_share, 100.0, places=6)
        self.assertIn(report["bottleneck"], STAGES)
        self.assertGreater(report["throughput"]["trajectories_per_min"], 0.0)
        self.assertGreater(report["write_bytes_total_median"], 0)
        for sub in ("resize", "grayscale", "gaussian"):
            self.assertIn(sub, report["stages"]["preprocess"]["substeps_median_s"])


class TestDemoSmoke(unittest.TestCase):
    def test_demo_small_params_runs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "demo.json"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "scripts" / "run_demo.py"),
                 "--n-traj", "1", "--frames", "10", "--reps", "2",
                 "--frame-size", "32", "--target-size", "16",
                 "--output", str(out)],
                capture_output=True, text=True, timeout=120, check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr[-2000:])
            report = json.loads(out.read_text(encoding="utf-8"))
            self.assertTrue(report["synthetic"])
            self.assertIn(report["bottleneck"], STAGES)


if __name__ == "__main__":
    unittest.main()
