"""具身数据管线逐环节计时基线（课题 G01，合成帧）。

四环节：抽帧 -> 对齐（合成时间戳/本体状态） -> 预处理（cv2 resize+灰度+高斯）
-> 写盘（PNG 到临时目录或 npz）。每环节用 ``time.perf_counter`` 重复计时取中位数，
峰值内存用 ``resource.getrusage`` 差值与 ``tracemalloc`` 峰值双口径报告。

注意：本模块全部输入为确定性种子合成帧/时间戳/本体状态，
非真实机器人视频与真实轨迹，数字只作本机管线基线，不得外推真实数据。
仅依赖标准库 + numpy + cv2。
"""

from __future__ import annotations

import resource
import statistics
import tempfile
import time
import tracemalloc
from pathlib import Path

import cv2
import numpy as np

STAGES = ("extract", "align", "preprocess", "write")

SYNTHETIC_NOTE = (
    "合成帧（确定性种子生成的渐变+移动色块+噪声小帧）与合成时间戳/本体状态，"
    "非真实机器人视频/真实轨迹；数字仅为本机管线计时基线。"
)


# ---------------------------------------------------------------------------
# 合成数据生成（确定性）
# ---------------------------------------------------------------------------

def generate_frames(n_frames: int, height: int = 64, width: int = 64,
                    seed: int = 0) -> np.ndarray:
    """生成 ``(n_frames, height, width, 3)`` uint8 合成帧序列。

    内容 = 水平渐变 + 随帧移动的色块 + 高斯噪声；同种子逐元素可复现。
    """
    if n_frames <= 0 or height <= 0 or width <= 0:
        raise ValueError(f"维度必须为正: n={n_frames}, h={height}, w={width}")
    rng = np.random.default_rng(seed)
    grad = np.linspace(40, 200, width, dtype=np.float32)[None, :, None]  # (1,W,1)
    grad = np.broadcast_to(grad, (height, width, 3)).copy()
    frames = np.empty((n_frames, height, width, 3), dtype=np.float32)
    block = max(4, min(height, width) // 6)
    for i in range(n_frames):
        frame = grad.copy()
        x0 = (i * 3) % max(1, width - block)
        y0 = (i * 2) % max(1, height - block)
        frame[y0:y0 + block, x0:x0 + block] = (220.0, 60.0, 60.0)
        frame += rng.normal(0, 8, size=frame.shape).astype(np.float32)
        frames[i] = frame
    return np.clip(frames, 0, 255).astype(np.uint8)


def make_timestamps(n_frames: int, fps: float = 30.0) -> np.ndarray:
    """等间隔合成时间戳（秒）。"""
    if fps <= 0:
        raise ValueError(f"fps 必须为正: {fps}")
    return np.arange(n_frames, dtype=np.float64) / float(fps)


def make_proprio(n_frames: int, dim: int = 6, seed: int = 0) -> np.ndarray:
    """合成本体状态：随机游走轨迹 ``(n_frames, dim)``，确定性。"""
    rng = np.random.default_rng(seed + 10_000)
    steps = rng.normal(0, 0.05, size=(n_frames, dim))
    return np.cumsum(steps, axis=0).astype(np.float64)


# ---------------------------------------------------------------------------
# 四环节
# ---------------------------------------------------------------------------

def stage_extract(frames: np.ndarray, stride: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """抽帧：按步长选取帧，返回 (源索引, 抽出帧)。"""
    if stride <= 0:
        raise ValueError(f"stride 必须为正: {stride}")
    indices = np.arange(0, len(frames), stride)
    return indices, frames[indices]


def stage_align(selected_indices: np.ndarray, frame_timestamps: np.ndarray,
                proprio_timestamps: np.ndarray, tolerance: float = 1e-6) -> dict:
    """对齐：抽出帧的时间戳与本体状态时间戳做最近邻匹配。

    本体时间戳缺失（缺帧/丢包）时对应帧计为 missing，如实报告个数，
    不插值、不假装对齐成功。返回成功率与对齐/缺失索引。
    """
    frame_timestamps = np.asarray(frame_timestamps, dtype=np.float64)
    proprio_timestamps = np.asarray(proprio_timestamps, dtype=np.float64)
    if len(proprio_timestamps) == 0:
        aligned_pos: list[int] = []
        missing_pos = list(range(len(frame_timestamps)))
        nearest = np.empty(0, dtype=int)
    else:
        pos = np.searchsorted(proprio_timestamps, frame_timestamps)
        pos_c = np.clip(pos, 0, len(proprio_timestamps) - 1)
        pos_l = np.clip(pos - 1, 0, len(proprio_timestamps) - 1)
        d_right = np.abs(proprio_timestamps[pos_c] - frame_timestamps)
        d_left = np.abs(proprio_timestamps[pos_l] - frame_timestamps)
        nearest = np.where(d_left <= d_right, pos_l, pos_c)
        diffs = np.abs(proprio_timestamps[nearest] - frame_timestamps)
        ok = diffs <= tolerance
        aligned_pos = [int(i) for i in np.nonzero(ok)[0]]
        missing_pos = [int(i) for i in np.nonzero(~ok)[0]]
    n = len(frame_timestamps)
    return {
        "n_selected": int(n),
        "n_aligned": len(aligned_pos),
        "n_missing": len(missing_pos),
        "success_rate": (len(aligned_pos) / n) if n else 0.0,
        "aligned_frame_indices": [int(selected_indices[i]) for i in aligned_pos],
        "missing_frame_indices": [int(selected_indices[i]) for i in missing_pos],
        "aligned_proprio_indices": [int(nearest[i]) for i in aligned_pos] if len(proprio_timestamps) else [],
    }


def stage_preprocess(frames: np.ndarray, target_size: int = 32) -> dict:
    """预处理：cv2 resize -> 灰度 -> 高斯模糊，逐子步累计计时。"""
    resized = np.empty((len(frames), target_size, target_size, 3), dtype=np.uint8)
    gray = np.empty((len(frames), target_size, target_size), dtype=np.uint8)
    blurred = np.empty_like(gray)
    sub = {"resize": 0.0, "grayscale": 0.0, "gaussian": 0.0}
    for i, frame in enumerate(frames):
        t0 = time.perf_counter()
        resized[i] = cv2.resize(frame, (target_size, target_size), interpolation=cv2.INTER_AREA)
        sub["resize"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        gray[i] = cv2.cvtColor(resized[i], cv2.COLOR_BGR2GRAY)
        sub["grayscale"] += time.perf_counter() - t0
        t0 = time.perf_counter()
        blurred[i] = cv2.GaussianBlur(gray[i], (5, 5), 0)
        sub["gaussian"] += time.perf_counter() - t0
    return {"resized": resized, "gray": gray, "blurred": blurred, "substeps_s": sub}


def stage_write(frames: np.ndarray, out_dir: Path, mode: str = "png") -> dict:
    """写盘：PNG 逐帧写入临时目录（mode='png'）或整批 npz（mode='npz'），统计字节。"""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if mode == "png":
        total = 0
        for i, frame in enumerate(frames):
            ok, buf = cv2.imencode(".png", frame)
            if not ok:
                raise RuntimeError(f"PNG 编码失败: 第 {i} 帧")
            target = out_dir / f"frame_{i:05d}.png"
            target.write_bytes(buf.tobytes())
            total += target.stat().st_size
        return {"mode": mode, "n_files": len(frames), "bytes_total": int(total),
                "bytes_per_frame": (total / len(frames)) if len(frames) else 0.0}
    if mode == "npz":
        target = out_dir / "frames.npz"
        np.savez_compressed(target, frames=frames)
        size = target.stat().st_size
        return {"mode": mode, "n_files": 1, "bytes_total": int(size),
                "bytes_per_frame": (size / len(frames)) if len(frames) else 0.0}
    raise ValueError(f"不支持的写盘模式: {mode!r}（仅 png/npz）")


# ---------------------------------------------------------------------------
# 计时与内存
# ---------------------------------------------------------------------------

def _rusage_mb() -> float:
    """Linux ru_maxrss 单位 KB -> MB。"""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def time_stage(fn, reps: int = 5, warmup: int = 1) -> dict:
    """重复执行 fn，报告墙钟中位数与峰值内存（rusage 差值 + tracemalloc 峰值）。

    tracemalloc 在计时回路内启停，会给墙钟带一点固定开销（子毫秒级/次），
    四环节同口径，故占比对比仍成立；绝对值引用时须注明此口径。
    """
    if reps <= 0:
        raise ValueError(f"reps 必须为正: {reps}")
    result = None
    for _ in range(max(0, warmup)):
        result = fn()
    base_rusage = _rusage_mb()
    times: list[float] = []
    trace_peaks_mb: list[float] = []
    for _ in range(reps):
        tracemalloc.start()
        t0 = time.perf_counter()
        result = fn()
        elapsed = time.perf_counter() - t0
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        times.append(elapsed)
        trace_peaks_mb.append(peak / (1024.0 * 1024.0))
    return {
        "median_s": float(statistics.median(times)),
        "mean_s": float(statistics.mean(times)),
        "min_s": float(min(times)),
        "max_s": float(max(times)),
        "reps_s": [float(t) for t in times],
        "n_reps": int(reps),
        "peak_mem_mb_tracemalloc": float(max(trace_peaks_mb)) if trace_peaks_mb else 0.0,
        "peak_mem_mb_rusage_delta": float(max(0.0, _rusage_mb() - base_rusage)),
        "result": result,
    }


# ---------------------------------------------------------------------------
# 整管线
# ---------------------------------------------------------------------------

def run_pipeline(n_traj: int = 3, frames_per_traj: int = 100, seed: int = 0,
                 frame_size: int = 64, stride: int = 2, target_size: int = 32,
                 fps: float = 30.0, reps: int = 5, write_mode: str = "png",
                 drop_proprio_indices: tuple[int, ...] | list[int] = ()) -> dict:
    """跑完整四环节管线并汇成计时表（含占比、吞吐、瓶颈）。

    ``drop_proprio_indices`` 可人为删去本体时间戳若干个模拟缺帧/丢包，
    对齐环节须如实报告缺失数（测试用，正式基准默认无缺）。
    """
    if n_traj <= 0 or frames_per_traj <= 0:
        raise ValueError("n_traj / frames_per_traj 必须为正")
    drop = set(int(i) for i in drop_proprio_indices)
    per_traj: list[dict] = []
    stage_medians: dict[str, list[float]] = {s: [] for s in STAGES}
    trace_peaks: dict[str, list[float]] = {s: [] for s in STAGES}
    rusage_deltas: dict[str, list[float]] = {s: [] for s in STAGES}
    substep_medians: dict[str, list[float]] = {"resize": [], "grayscale": [], "gaussian": []}
    write_bytes: list[int] = []
    align_totals = {"n_selected": 0, "n_aligned": 0, "n_missing": 0}

    with tempfile.TemporaryDirectory(prefix="g01-pipeline-") as tmp:
        tmp_path = Path(tmp)
        for traj in range(n_traj):
            frames = generate_frames(frames_per_traj, frame_size, frame_size, seed=seed + traj)
            timestamps = make_timestamps(frames_per_traj, fps)
            proprio = make_proprio(frames_per_traj, seed=seed + traj)
            proprio_ts = timestamps[[i for i in range(frames_per_traj) if i not in drop]]

            t_extract = time_stage(lambda: stage_extract(frames, stride), reps=reps)
            indices, extracted = t_extract["result"]

            def _align() -> dict:
                return stage_align(indices, timestamps[indices], proprio_ts)

            t_align = time_stage(_align, reps=reps)
            align_res: dict = t_align["result"]
            for key in align_totals:
                align_totals[key] += int(align_res[key])
            aligned_set = set(align_res["aligned_frame_indices"])
            aligned_pos = [j for j, idx in enumerate(indices.tolist()) if idx in aligned_set]
            aligned_frames = extracted[aligned_pos] if aligned_pos else extracted[:0]

            t_pre = time_stage(lambda: stage_preprocess(aligned_frames, target_size), reps=reps)
            pre_res: dict = t_pre["result"]
            for name in substep_medians:
                substep_medians[name].append(pre_res["substeps_s"][name])

            out_dir = tmp_path / f"traj{traj}"
            t_write = time_stage(lambda: stage_write(pre_res["resized"], out_dir, write_mode),
                                 reps=reps)
            write_res: dict = t_write["result"]
            write_bytes.append(int(write_res["bytes_total"]))

            timings = {"extract": t_extract, "align": t_align,
                       "preprocess": t_pre, "write": t_write}
            for stage in STAGES:
                stage_medians[stage].append(timings[stage]["median_s"])
                trace_peaks[stage].append(timings[stage]["peak_mem_mb_tracemalloc"])
                rusage_deltas[stage].append(timings[stage]["peak_mem_mb_rusage_delta"])
            per_traj.append({
                "traj": traj,
                "input_frames": int(frames_per_traj),
                "extracted_frames": int(len(extracted)),
                "stages_median_s": {s: timings[s]["median_s"] for s in STAGES},
                "align": {k: align_res[k] for k in
                          ("n_selected", "n_aligned", "n_missing", "success_rate")},
                "write_bytes_total": int(write_res["bytes_total"]),
                "preprocess_substeps_s": dict(pre_res["substeps_s"]),
            })
            _ = proprio  # 本体状态数组已生成的合成轨迹，对齐环节只用其时间戳口径

    stages: dict[str, dict] = {}
    for stage in STAGES:
        stages[stage] = {
            "median_s": float(statistics.median(stage_medians[stage])),
            "peak_mem_mb_tracemalloc": float(max(trace_peaks[stage])),
            "peak_mem_mb_rusage_delta": float(max(rusage_deltas[stage])),
        }
    total = sum(stages[s]["median_s"] for s in STAGES)
    for stage in STAGES:
        stages[stage]["share_pct"] = (100.0 * stages[stage]["median_s"] / total) if total > 0 else 0.0
    stages["preprocess"]["substeps_median_s"] = {
        name: float(statistics.median(vals)) for name, vals in substep_medians.items()
    }
    stages["write"]["bytes_total_median"] = int(statistics.median(write_bytes))
    n_extracted_per_traj = per_traj[0]["extracted_frames"] if per_traj else 0
    bottleneck = max(STAGES, key=lambda s: stages[s]["median_s"]) if total > 0 else ""
    return {
        "synthetic": True,
        "note": SYNTHETIC_NOTE,
        "config": {
            "n_traj": n_traj, "frames_per_traj": frames_per_traj, "seed": seed,
            "frame_size": frame_size, "stride": stride, "target_size": target_size,
            "fps": fps, "reps": reps, "write_mode": write_mode,
            "dropped_proprio_indices": sorted(drop),
        },
        "stages": stages,
        "total_median_s_per_traj": float(total),
        "throughput": {
            "trajectories_per_min": (60.0 / total) if total > 0 else 0.0,
            "input_frames_per_s": (frames_per_traj / total) if total > 0 else 0.0,
            "extracted_frames_per_s": (n_extracted_per_traj / total) if total > 0 else 0.0,
        },
        "bottleneck": bottleneck,
        "bottleneck_share_pct": stages[bottleneck]["share_pct"] if bottleneck else 0.0,
        "align_summary": {
            **align_totals,
            "success_rate": (align_totals["n_aligned"] / align_totals["n_selected"])
            if align_totals["n_selected"] else 0.0,
        },
        "write_bytes_total_median": int(statistics.median(write_bytes)),
        "per_traj": per_traj,
    }
