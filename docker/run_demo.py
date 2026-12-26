"""Run DKT-1.3B on TransPhy3D sequences and compare with Table I of the paper.

Inference is the repository's own DKTPipeline.__call__ with its defaults. Only
the loading differs: the fixed prompts come from docker/prompt_embedding.safetensors
instead of the 11 GB text encoder, and the CLIP encoder (4.8 GB) and MoGe
(point clouds only), which depth inference does not use, are not loaded.
The metrics are written for this demo: the authors have not released theirs.

The verdict needs the 12 test sequences for which the limits were fixed. With
other or fewer sequences (LIMIT, SET_TEST) the demo prints "sample, no verdict".

Environment: DATA_DIR (/data), OUT_DIR (DATA_DIR/out), LIMIT (sequences per
set, 0 = all), REUSE=1 keeps predictions already in OUT_DIR.
"""
import glob
import io
import json
import os
import subprocess
import sys
import tarfile
import time

import numpy as np
import torch
from PIL import Image
from safetensors.torch import load_file

from dkt.pipelines import pipelines
from tools.common_utils import save_video
from tools.eval_utils import depth2disparity, transfer_pred_disp2depth

DATA = os.environ.get("DATA_DIR", "/data")
OUT = os.environ.get("OUT_DIR", os.path.join(DATA, "out"))
LIMIT = int(os.environ.get("LIMIT", "0"))
REUSE = os.environ.get("REUSE", "0") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))
EMBEDDING = os.environ.get("EMBEDDING", os.path.join(HERE, "prompt_embedding.safetensors"))
METRICS = ("REL %", "RMSE cm", "d1.05 %", "d1.10 %", "d1.25 %")
PAPER = (2.96, 19.50, 87.17, 97.09, 98.56)
LIMITS = (4.5, 19.5, 75.0, 92.0, 96.0)  # fixed before the first run: two upper, three lower limits
LIMITS_FOR = {f"test_0826_{i:04d}" for i in (1, 13, 25, 37, 50, 62, 74, 86, 99)} | {
    f"test_0827_table_with_robot_{i:04d}" for i in (0, 15, 31)}


class CachedPrompter:
    """Stands in for WanPrompter: constant embeddings, padded with zeros."""

    def __init__(self, path):
        self.table = load_file(path)

    def encode_prompt(self, prompt, positive=True, device="cuda"):
        del positive
        row = self.table[prompt or "empty"]
        padded = torch.zeros(1, 512, row.shape[1], dtype=row.dtype)
        padded[0, :row.shape[0]] = row
        return padded.to(device)


class DepthPipeline(pipelines.DKTPipeline):
    """DKTPipeline(is_depth=True) without the parts that depth does not use."""

    def init_model(self, model_id):
        base = "alibaba-pai/Wan2.1-Fun-1.3B-Control"
        pipe = pipelines.WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device=torch.device("cuda"),
            model_configs=[
                pipelines.ModelConfig(model_id=base, offload_device="cpu",
                                      origin_file_pattern="diffusion_pytorch_model*.safetensors"),
                pipelines.ModelConfig(model_id=base, offload_device="cpu",
                                      origin_file_pattern="Wan2.1_VAE.pth")])
        lora = pipelines.ModelConfig(model_id=model_id, origin_file_pattern="*.safetensors")
        lora.download_if_necessary()
        pipe.load_lora(pipe.dit, lora.path, alpha=1.0)
        pipe.enable_vram_management()
        pipe.prompter = CachedPrompter(EMBEDDING)
        return pipe

    def load_moge_model(self):
        return None


def read_sequence(path):
    """RGB frames, depth in metres and normals of one WebDataset file."""
    files = {}
    with tarfile.open(path) as tar:
        for member in tar:
            if member.isfile():
                frame, kind = os.path.basename(member.name).split(".", 1)
                files.setdefault(frame, {})[kind] = tar.extractfile(member).read()
    rgb, depth, normal = [], [], []
    for frame in sorted(files):
        item = files[frame]
        if json.loads(item["depth.json"])["max_depth"] <= 0:
            continue  # frame 30 of every parametric sequence is black, without depth
        rgb.append(Image.open(io.BytesIO(item["image.png"])).convert("RGB"))
        raw = np.array(Image.open(io.BytesIO(item["depth.png"]))).astype(np.float32)
        depth.append(raw / 65535.0 * json.loads(item["depth.json"])["max_depth"])
        normal.append(np.array(Image.open(io.BytesIO(item["normal.png"])).convert("RGB")))
    return rgb, np.stack(depth), np.stack(normal)


def predict(pipe, frames):
    """DKTPipeline.__call__ on frames in memory instead of a video file."""
    original = pipelines.extract_frames_from_video_file
    pipelines.extract_frames_from_video_file = lambda _: (frames, 30.0)
    try:
        return pipe("in memory")
    finally:
        pipelines.extract_frames_from_video_file = original


def scores(pred, gt, mask):
    p, g = pred[mask].astype(np.float64), gt[mask].astype(np.float64)
    ratio = np.maximum(p / g, g / p)
    return [100 * np.mean(np.abs(p - g) / g), 100 * np.sqrt(np.mean((p - g) ** 2))] + [
        100 * np.mean(ratio < limit) for limit in (1.05, 1.10, 1.25)]


def scores_per_frame(pred, gt, mask, limit):
    """As in DepthCrafter's benchmark/eval, whose practice the paper follows:
    prediction clipped to the largest valid depth, metrics averaged over frames."""
    pred = np.clip(pred, 1e-3, limit)
    return np.mean([scores(pred[k], gt[k], mask[k]) for k in range(len(gt)) if mask[k].any()], axis=0).tolist()


def object_pixels(normal, near):
    """Near pixels whose normal differs from the table (the commonest normal)."""
    out = np.zeros_like(near)
    for k, (n, valid) in enumerate(zip(normal, near)):
        code = (n[valid].astype(np.int64) >> 3) @ np.array([1024, 32, 1])
        values, counts = np.unique(code, return_counts=True)
        inside = n[valid][code == values[counts.argmax()]]
        table = np.median(inside, axis=0) / 127.5 - 1
        unit = n / 127.5 - 1
        cosine = unit @ table / (np.linalg.norm(unit, axis=-1) * np.linalg.norm(table) + 1e-6)
        out[k] = valid & (cosine < np.cos(np.radians(10)))
    return out


def evaluate(disparity, gt, normal):
    near = (gt > 0.3) & (gt < 1.5)
    result = {}
    depth, scale, shift = transfer_pred_disp2depth(disparity, gt, near, return_scale_shift=True)
    result["near"] = scores(depth, gt, near)
    result["per_frame"] = scores_per_frame(depth, gt, near, 1.5)
    result["objects"] = scores(depth, gt, object_pixels(normal, near))
    result["scale_shift"] = [float(scale[0]), float(shift[0])]
    constant = np.full_like(gt, 1.0 / depth2disparity(gt)[near].mean())
    result["constant"] = scores(constant, gt, near)
    everything = gt > 0
    to_5m = (gt > 0.3) & (gt < 5)
    result["to_5m"] = scores(transfer_pred_disp2depth(disparity, gt, to_5m), gt, to_5m)
    result["full"] = scores(transfer_pred_disp2depth(disparity, gt, everything), gt, everything)
    return result


def gpu_temperature():
    query = ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"]
    return int(subprocess.run(query, stdout=subprocess.PIPE, check=True).stdout.split()[0])


def line(name, values):
    print(f"{name:34s}" + "".join(f"{v:10.2f}" for v in values), flush=True)


def main():
    os.makedirs(OUT, exist_ok=True)
    os.chdir(DATA)  # the pipeline looks for ./checkpoints
    pipe, report = None, {}
    for group in ("test", "parametric"):
        paths = sorted(glob.glob(os.path.join(DATA, "transphy3d", group, "*.tar")),
                       key=lambda p: (len(os.path.basename(p)), p))
        for path in paths[:LIMIT or None]:
            name = group + "_" + os.path.basename(path)[:-4]
            rgb, gt, normal = read_sequence(path)
            saved = os.path.join(OUT, name + ".npz")
            if not (REUSE and os.path.exists(saved)):
                if gpu_temperature() > 80:
                    sys.exit("[demo] GPU above 80 C: stopped, run again later with REUSE=1")
                pipe = pipe or DepthPipeline()
                torch.cuda.reset_peak_memory_stats()
                start = time.time()
                prediction = predict(pipe, rgb)
                seconds = time.time() - start
                save_video(prediction["colored_depth_map"], os.path.join(OUT, name + ".mp4"), fps=25)
                np.savez_compressed(saved, disparity=prediction["depth_map"].astype(np.float32),
                                    seconds=seconds, peak=torch.cuda.max_memory_reserved() / 1e9)
            data = np.load(saved)
            result = evaluate(data["disparity"], gt, normal)
            result.update(frames=len(rgb), seconds=float(data["seconds"]), peak_gb=float(data["peak"]))
            report[name] = result
            line(f"{name} ({len(rgb)} fr, {result['seconds']:.0f} s)", result["near"])
            with open(os.path.join(OUT, "report.json"), "w", encoding="utf-8") as f:
                json.dump(report, f, indent=1)

    if not any(n.startswith("test") for n in report):
        sys.exit("[demo] RESULT: FAIL (no test sequences; run docker/fetch_data.sh)")
    print("\nMean over sequences" + " " * 15 + "".join(f"{m:>10s}" for m in METRICS))
    line("paper, Table I (14B model)", PAPER)
    means = {}
    for group in ("test", "parametric"):
        rows = [r for n, r in report.items() if n.startswith(group)]
        for kind, label in (("near", "0.3-1.5 m"), ("per_frame", "clipped"),
                            ("objects", "objects only"), ("to_5m", "0.3-5 m *"),
                            ("full", "all depths"), ("constant", "constant depth")):
            if rows:
                means[group, kind] = np.mean([r[kind] for r in rows], axis=0)
                line(f"{group} ({len(rows)}), {label}", means[group, kind])
    frames = sum(r["frames"] for r in report.values())
    print(f"time per frame {1000 * sum(r['seconds'] for r in report.values()) / frames:.0f} ms "
          f"(paper 167, on an L20); peak GPU memory {max(r['peak_gb'] for r in report.values()):.2f} GB (paper 11.19)")
    print("* range tried after the first runs, not part of the criterion")

    tested = {n for n in report if n.startswith("test")}
    print(f"[demo] limits on test, 0.3-1.5 m, mean of {len(tested)} sequences:")
    passed = True
    for k, (name, value, limit) in enumerate(zip(METRICS, means["test", "near"], LIMITS)):
        good = value <= limit if k < 2 else value >= limit
        passed = passed and good
        print(f"[demo]   {name:8s} {value:6.2f}  limit {'<=' if k < 2 else '>='} {limit:4.1f}  "
              f"{'met' if good else 'NOT met'}")
    if tested != LIMITS_FOR:
        print("[demo] RESULT: sample, no verdict (the limits are for the mean of the 12 sequences of fetch_data.sh)")
        return 0
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    sys.exit(main())
