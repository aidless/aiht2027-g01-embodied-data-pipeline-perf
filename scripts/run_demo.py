"""G01 管线逐环节计时基准样本（合成帧）。

固定种子跑基准样本（默认 3 条轨迹 x 100 帧），逐环节输出墙钟中位数、
吞吐（轨迹/分钟、帧/秒）、各环节占比与第一瓶颈判定，写 results/demo.json。

明确：合成帧非真实机器人视频，数字仅为本机管线计时基线。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from pipeline_timing import STAGES, run_pipeline  # noqa: E402

STAGE_CN = {"extract": "抽帧", "align": "对齐", "preprocess": "预处理", "write": "写盘"}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="G01 合成帧管线逐环节计时基准")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n-traj", type=int, default=3)
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--frame-size", type=int, default=64)
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--target-size", type=int, default=32)
    parser.add_argument("--reps", type=int, default=5)
    parser.add_argument("--write-mode", choices=("png", "npz"), default="png")
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "results" / "demo.json")
    args = parser.parse_args(argv)

    report = run_pipeline(
        n_traj=args.n_traj, frames_per_traj=args.frames, seed=args.seed,
        frame_size=args.frame_size, stride=args.stride, target_size=args.target_size,
        reps=args.reps, write_mode=args.write_mode,
    )

    print("说明: 合成帧（种子生成）非真实机器人视频；时间戳/本体状态亦为合成，仅作本机计时基线。")
    print(f"配置: {args.n_traj} 条轨迹 x {args.frames} 帧, 帧 {args.frame_size}x{args.frame_size}, "
          f"stride={args.stride}, 预处理目标 {args.target_size}x{args.target_size}, reps={args.reps}")
    print(f"{'环节':<10}{'墙钟中位数(s)':>16}{'占比%':>10}{'峰值内存MB(tracemalloc)':>26}")
    for stage in STAGES:
        info = report["stages"][stage]
        print(f"{STAGE_CN[stage]:<10}{info['median_s']:>16.6f}{info['share_pct']:>10.2f}"
              f"{info['peak_mem_mb_tracemalloc']:>26.3f}")
    sub = report["stages"]["preprocess"]["substeps_median_s"]
    print("预处理子步(s): " + ", ".join(f"{k}={v:.6f}" for k, v in sub.items()))
    thr = report["throughput"]
    print(f"总墙钟中位数/轨迹: {report['total_median_s_per_traj']:.6f} s")
    print(f"吞吐: {thr['trajectories_per_min']:.2f} 轨迹/分钟, "
          f"{thr['input_frames_per_s']:.1f} 输入帧/秒, {thr['extracted_frames_per_s']:.1f} 抽出帧/秒")
    print(f"对齐: 选中 {report['align_summary']['n_selected']}, 对齐 {report['align_summary']['n_aligned']}, "
          f"缺失 {report['align_summary']['n_missing']}, 成功率 {report['align_summary']['success_rate']:.3f}")
    print(f"写盘字节量中位数/轨迹: {report['write_bytes_total_median']} B")
    print(f"第一瓶颈: {report['bottleneck']} ({STAGE_CN.get(report['bottleneck'], '')}), "
          f"占比 {report['bottleneck_share_pct']:.2f}%")

    output = args.output if args.output.is_absolute() else REPO_ROOT / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"已写: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
