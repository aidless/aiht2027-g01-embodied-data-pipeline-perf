"""环境探针的单元测试，只用标准库 unittest。

跑法（在仓库根目录）：
    python3 -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from env_probe import build_report, load_config  # noqa: E402


class TestEnvProbe(unittest.TestCase):
    """探针只验两件事：自己的配置文件合法、缺件如实报缺不冒充通过。"""

    def test_topic_config_is_valid(self) -> None:
        config = load_config(REPO_ROOT / "topic_config.json")
        self.assertTrue(config["code"])
        self.assertTrue(config["title"])
        self.assertTrue(config["direction"])

    def test_report_lists_missing_paths(self) -> None:
        config = {
            "code": "TEST",
            "title": "测试配置",
            "direction": "测试方向",
            "required_packages": [],
            "required_commands": [],
            "required_paths": ["data/does-not-exist-marker"],
            "hardware_notes": [],
        }
        report = build_report(config, REPO_ROOT)
        path_items = [item for item in report["items"] if item["kind"] == "path"]
        self.assertEqual(len(path_items), 1)
        self.assertEqual(path_items[0]["status"], "missing")
        self.assertTrue(report["probe_ran"])

    def test_load_config_rejects_missing_title(self) -> None:
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = Path(tmp_dir) / "bad_config.json"
            path.write_text(json.dumps({"code": "X", "direction": "Y"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_config(path)


if __name__ == "__main__":
    unittest.main()
