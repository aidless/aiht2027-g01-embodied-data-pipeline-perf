"""立项环境探针：只报告本机缺件，不把缺件洗成通过。

用途是开工前量清楚「这个课题在本机缺什么」：Python 包、系统命令、
本地数据路径和 GPU 工具，逐项给出 found / missing / not_found / unknown。
探针跑通只代表清单本身可读，不代表课题本身可行。
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def load_config(path: Path) -> dict:
    """读 topic_config.json 并校验最小字段，格式不对带文件名抛错。"""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"配置文件 {path} 顶层必须是 JSON 对象")
    for field in ("code", "title", "direction"):
        if not data.get(field):
            raise ValueError(f"配置文件 {path} 缺字段 {field} 或为空")
    for field in ("required_packages", "required_commands", "required_paths", "hardware_notes"):
        value = data.get(field, [])
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            raise ValueError(f"配置文件 {field} 必须是字符串列表，实际得到: {value!r}")
        data[field] = value
    return data


def package_status(name: str) -> dict:
    """用 find_spec 查包在不在，不真正 import，避免重依赖拖慢探针。"""
    try:
        spec = importlib.util.find_spec(name)
    except (ImportError, ValueError, AttributeError) as error:
        return {"kind": "package", "name": name, "status": "unknown", "detail": str(error)}
    if spec is None:
        return {"kind": "package", "name": name, "status": "missing", "detail": "未安装"}
    return {"kind": "package", "name": name, "status": "found", "detail": str(spec.origin or "")}


def command_status(name: str) -> dict:
    """用 PATH 查找命令在不在，找不到就是缺件，不猜安装方法。"""
    found_path = shutil.which(name)
    if found_path is None:
        return {"kind": "command", "name": name, "status": "not_found", "detail": "不在 PATH 中"}
    return {"kind": "command", "name": name, "status": "found", "detail": found_path}


def gpu_status() -> dict:
    """有 nvidia-smi 就问一句型号和显存，没有就如实报 not_found。"""
    tool = shutil.which("nvidia-smi")
    if tool is None:
        return {"kind": "gpu", "name": "nvidia-smi", "status": "not_found", "detail": "本机无 NVIDIA 工具"}
    try:
        result = subprocess.run(
            [tool, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"kind": "gpu", "name": "nvidia-smi", "status": "unknown", "detail": str(error)}
    if result.returncode != 0:
        return {"kind": "gpu", "name": "nvidia-smi", "status": "unknown", "detail": result.stderr.strip()}
    first_line = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
    return {"kind": "gpu", "name": "nvidia-smi", "status": "found", "detail": first_line}


def path_status(repo_root: Path, relative_path: str) -> dict:
    """相对仓库根目录查路径在不在，探针不访问仓库外的路径。"""
    target = repo_root / relative_path
    if target.exists():
        return {"kind": "path", "name": relative_path, "status": "found", "detail": str(target)}
    return {"kind": "path", "name": relative_path, "status": "missing", "detail": f"期望路径: {target}"}


def build_report(config: dict, repo_root: Path) -> dict:
    """把配置里的每一项必需件逐个探一遍，汇成一份可存盘的报告。"""
    items = [package_status(name) for name in config.get("required_packages", [])]
    items += [command_status(name) for name in config.get("required_commands", [])]
    items += [path_status(repo_root, rel) for rel in config.get("required_paths", [])]
    items.append(gpu_status())

    summary: dict[str, int] = {}
    for item in items:
        summary[item["status"]] = summary.get(item["status"], 0) + 1

    return {
        "topic_code": config["code"],
        "title": config["title"],
        "direction": config["direction"],
        "probe_ran": True,
        "python_version": platform.python_version(),
        "hardware_notes": config.get("hardware_notes", []),
        "items": items,
        "summary": summary,
    }


def main(argv: list[str] | None = None) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="AIHT2027 课题立项环境探针")
    parser.add_argument("--config", type=Path, default=repo_root / "topic_config.json", help="课题配置文件路径")
    parser.add_argument("--output", type=Path, default=None, help="把报告 JSON 写到这个路径")
    args = parser.parse_args(argv)

    try:
        config = load_config(args.config)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"配置读取失败: {error}", file=sys.stderr)
        return 2

    report = build_report(config, repo_root)
    print(f"课题 {report['topic_code']} · {report['title']}")
    for item in report["items"]:
        print(f"[{item['status']}] {item['kind']}: {item['name']} -- {item['detail']}")
    print(f"汇总: {json.dumps(report['summary'], ensure_ascii=False)}")
    print("说明: 这只是缺件清单，missing/not_found 不是失败退出，补齐前不要声称原型可跑。")

    if args.output is not None:
        output_path = args.output if args.output.is_absolute() else repo_root / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
