import os
import json
import argparse
import numpy as np
import pandas as pd

from clip_extractor import read_video_frames_rgb
from distortions import DISTORTION_NAMES, PARAM_BOUNDS, apply_distortion, apply_h264
from lpips_metrics import ThreeLPIPSCalculator


def load_calibration_subset(manifest_csv: str, num_fall: int = 20, num_nonfall: int = 20, seed: int = 42):
    """
    Sample a deterministic stratified subset of TRAIN clips only (zero val/test leakage).
    """
    df = pd.read_csv(manifest_csv)
    train_df = df[df["split"] == "train"].copy()

    rng = np.random.RandomState(seed)
    fall_df = train_df[train_df["class_label"] == 1]
    nonfall_df = train_df[train_df["class_label"] == 0]

    n_f = min(num_fall, len(fall_df))
    n_nf = min(num_nonfall, len(nonfall_df))

    idx_f = rng.choice(fall_df.index.values, size=n_f, replace=False)
    idx_nf = rng.choice(nonfall_df.index.values, size=n_nf, replace=False)
    sub_df = train_df.loc[np.concatenate([idx_f, idx_nf])].sort_values("clip_id").reset_index(drop=True)

    clips = []
    for _, row in sub_df.iterrows():
        data = np.load(str(row["clip_path"]).replace("\\", "/"))
        clips.append({
            "clip_id": row["clip_id"],
            "video_id": row["video_id"],
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            "label": int(row["class_label"]),
            "frames": data["frames"],      # RGB uint8 (T, H, W, 3)
            "bboxes": data["bboxes"],      # float32 (T, 4)
        })
    return clips


def eval_mean_lpips(
    clips: list,
    calc: ThreeLPIPSCalculator,
    dist_name: str,
    param: float,
    seed: int = 42,
    target_metric: str = "whole",
    compute_all_three: bool = False,
):
    wholes, persons, sals = [], [], []
    for i, item in enumerate(clips):
        dist_frames = apply_distortion(item["frames"], dist_name, param, seed=seed + i)
        if compute_all_three:
            m = calc.compute_all(item["frames"], dist_frames, item["bboxes"])
            wholes.append(m["whole_lpips"])
            persons.append(m["person_lpips"])
            sals.append(m["saliency_lpips"])
        elif target_metric == "person":
            persons.append(calc.compute_person_region(item["frames"], dist_frames, item["bboxes"]))
        else:
            wholes.append(calc.compute_whole_only(item["frames"], dist_frames))

    if compute_all_three:
        return {
            "whole_lpips": float(np.mean(wholes)),
            "whole_std": float(np.std(wholes)),
            "person_lpips": float(np.mean(persons)),
            "person_std": float(np.std(persons)),
            "saliency_lpips": float(np.mean(sals)),
        }
    elif target_metric == "person":
        return {"person_lpips": float(np.mean(persons)), "person_std": float(np.std(persons))}
    return {"whole_lpips": float(np.mean(wholes)), "whole_std": float(np.std(wholes))}


def calibrate_continuous(
    clips: list,
    calc: ThreeLPIPSCalculator,
    dist_name: str,
    targets: list,
    target_metric: str = "whole",
    seed: int = 42,
    n_iters: int = 12,
):
    metric_key = "person_lpips" if target_metric == "person" else "whole_lpips"
    low_bound, high_bound = PARAM_BOUNDS[dist_name]
    results = []
    prev_param = low_bound

    for lvl_idx, target in enumerate(targets, start=1):
        lo = prev_param
        hi = high_bound

        # Verify bounds
        res_lo = eval_mean_lpips(clips, calc, dist_name, lo, seed=seed, target_metric=target_metric)
        if res_lo[metric_key] >= target:
            best_param = lo
        else:
            res_hi = eval_mean_lpips(clips, calc, dist_name, hi, seed=seed, target_metric=target_metric)
            if res_hi[metric_key] <= target:
                best_param = hi
            else:
                for _ in range(n_iters):
                    mid = 0.5 * (lo + hi)
                    m_res = eval_mean_lpips(clips, calc, dist_name, mid, seed=seed, target_metric=target_metric)
                    if m_res[metric_key] < target:
                        lo = mid
                    else:
                        hi = mid
                best_param = 0.5 * (lo + hi)

        metrics = eval_mean_lpips(clips, calc, dist_name, best_param, seed=seed, target_metric=target_metric, compute_all_three=True)
        prev_param = best_param
        results.append({
            "level": lvl_idx,
            "target_lpips": float(target),
            "param": float(best_param),
            **metrics,
        })
        print(
            f"  [{dist_name} | {target_metric}] L{lvl_idx} target={target:.3f} -> param={best_param:.4f} | "
            f"train person={metrics['person_lpips']:.4f} whole={metrics['whole_lpips']:.4f} sal={metrics['saliency_lpips']:.4f}",
            flush=True,
        )
    return results


def calibrate_h264(clips: list, calc: ThreeLPIPSCalculator, targets: list, target_metric: str = "whole", splits_file: str = "data/splits.json", seed: int = 42):
    """
    H.264 CRF is discrete (integer 0..51). Compresses each full continuous training video once per CRF,
    then slices the calibration clips [start_frame-1 : end_frame] to match real camera streaming.
    """
    metric_key = "person_lpips" if target_metric == "person" else "whole_lpips"
    with open(splits_file, "r", encoding="utf-8") as f:
        vid_meta = json.load(f)["videos"]

    unique_vids = sorted({c["video_id"] for c in clips})
    full_videos = {}
    for vid in unique_vids:
        v_info = vid_meta[vid]
        fps = 25.0 if "Coffee" in v_info["subset"] else 24.0
        v_path = str(v_info["video_path"]).replace("\\", "/")
        full_videos[vid] = (read_video_frames_rgb(v_path, target_size=(224, 224)), fps)

    cache = {}

    def eval_crf(crf_int: int, compute_all_three: bool = False):
        comp_videos = {}
        for vid, (v_frames, fps) in full_videos.items():
            comp_videos[vid] = apply_h264(v_frames, float(crf_int), seed=seed, fps=fps)

        wholes, persons, sals = [], [], []
        for c in clips:
            d_clip = comp_videos[c["video_id"]][c["start_frame"] - 1 : c["end_frame"]]
            if compute_all_three:
                m = calc.compute_all(c["frames"], d_clip, c["bboxes"])
                wholes.append(m["whole_lpips"])
                persons.append(m["person_lpips"])
                sals.append(m["saliency_lpips"])
            elif target_metric == "person":
                persons.append(calc.compute_person_region(c["frames"], d_clip, c["bboxes"]))
            else:
                wholes.append(calc.compute_whole_only(c["frames"], d_clip))

        if compute_all_three:
            return {
                "whole_lpips": float(np.mean(wholes)),
                "whole_std": float(np.std(wholes)),
                "person_lpips": float(np.mean(persons)),
                "person_std": float(np.std(persons)),
                "saliency_lpips": float(np.mean(sals)),
            }
        elif target_metric == "person":
            return {"person_lpips": float(np.mean(persons)), "person_std": float(np.std(persons))}
        return {"whole_lpips": float(np.mean(wholes)), "whole_std": float(np.std(wholes))}

    def get_crf_val(crf_int: int):
        if crf_int not in cache:
            cache[crf_int] = eval_crf(crf_int, compute_all_three=False)
        return cache[crf_int][metric_key]

    results = []
    prev_crf = 0
    for lvl_idx, target in enumerate(targets, start=1):
        lo, hi = prev_crf, 51
        while lo + 1 < hi:
            mid = (lo + hi) // 2
            val = get_crf_val(mid)
            if val < target:
                lo = mid
            else:
                hi = mid

        candidates = sorted(set([max(0, lo - 1), lo, hi, min(51, hi + 1)]))
        best_crf = min(candidates, key=lambda c: abs(get_crf_val(c) - target))
        metrics = eval_crf(best_crf, compute_all_three=True)
        prev_crf = best_crf
        results.append({
            "level": lvl_idx,
            "target_lpips": float(target),
            "param": int(best_crf),
            **metrics,
        })
        print(
            f"  [h264 full-video | {target_metric}] L{lvl_idx} target={target:.3f} -> crf={best_crf} | "
            f"train person={metrics['person_lpips']:.4f} whole={metrics['whole_lpips']:.4f} sal={metrics['saliency_lpips']:.4f}",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser(description="Calibrate distortion parameters to shared LPIPS levels on train subset.")
    parser.add_argument("--manifest", default="data/clean_clips_manifest.csv")
    parser.add_argument("--metric", choices=["whole", "person"], default="whole",
                        help="Target LPIPS region to calibrate against ('whole' or 'person').")
    parser.add_argument("--output", default=None, help="Defaults to results/calibrated_params.json (whole) or results/calibrated_params_person.json (person).")
    parser.add_argument("--levels", type=float, nargs="+", default=[0.08, 0.16, 0.24, 0.32, 0.40])
    parser.add_argument("--num-fall", type=int, default=20)
    parser.add_argument("--num-nonfall", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--only-h264", action="store_true", help="Recalibrate only h264 while preserving existing params.")
    args = parser.parse_args()

    if args.output is None:
        args.output = "results/calibrated_params_person.json" if args.metric == "person" else "results/calibrated_params.json"

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    clips = load_calibration_subset(args.manifest, num_fall=args.num_fall, num_nonfall=args.num_nonfall, seed=args.seed)
    print(f"Loaded {len(clips)} TRAIN clips for {args.metric.upper()}-LPIPS calibration ({sum(c['label']==1 for c in clips)} Fall, {sum(c['label']==0 for c in clips)} Non-fall).", flush=True)

    calc = ThreeLPIPSCalculator(net="alex")
    if args.only_h264 and os.path.exists(args.output):
        with open(args.output, "r", encoding="utf-8") as f:
            output = json.load(f)
    else:
        output = {
            "calibration_metric": args.metric,
            "target_levels": [float(x) for x in args.levels],
            "num_train_clips": len(clips),
            "seed": args.seed,
            "lpips_net": "alex",
            "distortions": {},
        }

    target_dists = ["h264"] if args.only_h264 else DISTORTION_NAMES
    for dist_name in target_dists:
        print(f"\nCalibrating {dist_name} ({args.metric} LPIPS)...", flush=True)
        if dist_name == "h264":
            output["distortions"][dist_name] = calibrate_h264(clips, calc, args.levels, target_metric=args.metric, splits_file=args.splits, seed=args.seed)
        else:
            output["distortions"][dist_name] = calibrate_continuous(clips, calc, dist_name, args.levels, target_metric=args.metric, seed=args.seed)

    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print(f"\nSaved calibrated parameters to {args.output}", flush=True)


if __name__ == "__main__":
    main()
