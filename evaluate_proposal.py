import os
import json
import zlib
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

from fixed_f_model import FixedFallDetectorF
from clip_extractor import read_video_frames_rgb
from distortions import DISTORTION_NAMES, apply_distortion, apply_h264
from lpips_metrics import ThreeLPIPSCalculator

# Distortions applied to the full continuous camera video before slicing 16-frame clips:
FULL_VIDEO_DISTORTIONS = {"gaussian_blur", "gaussian_noise", "low_light", "h264"}


DIST_DISPLAY = {
    "gaussian_blur": "Gaussian Blur",
    "motion_blur": "Motion Blur",
    "gaussian_noise": "Gaussian Noise",
    "low_light": "Low-Light Degradation",
    "h264": "H.264 Compression",
}


def compute_metrics_from_arrays(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))

    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    fnr = 1.0 - recall if not np.isnan(recall) else np.nan
    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    f1 = (2 * precision * recall / (precision + recall)) if (
        not np.isnan(precision) and not np.isnan(recall) and (precision + recall) > 0
    ) else (0.0 if (tp + fp + fn) > 0 else np.nan)
    acc = (tp + tn) / len(y_true) if len(y_true) > 0 else np.nan

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "recall": recall, "precision": precision, "f1": f1, "fnr": fnr, "accuracy": acc,
    }


def video_cluster_bootstrap_ci(
    cond_df: pd.DataFrame,
    video_ids: list,
    boot_indices: np.ndarray,
) -> dict:
    """
    95% bootstrap confidence intervals over test videos (cluster bootstrap).
    Uses shared pre-sampled boot_indices shape (n_boot, n_videos) so CIs and comparisons align across conditions.
    """
    vid_groups = {}
    for vid in video_ids:
        sub = cond_df[cond_df["video_id"] == vid]
        vid_groups[vid] = {
            "y_true": sub["gt"].values,
            "y_pred": sub["pred"].values,
        }

    recs, precs, f1s, fnrs = [], [], [], []
    n_vids = len(video_ids)
    for b in range(boot_indices.shape[0]):
        sel = boot_indices[b]
        yt = np.concatenate([vid_groups[video_ids[i]]["y_true"] for i in sel])
        yp = np.concatenate([vid_groups[video_ids[i]]["y_pred"] for i in sel])
        m = compute_metrics_from_arrays(yt, yp)
        recs.append(m["recall"])
        precs.append(m["precision"])
        f1s.append(m["f1"])
        fnrs.append(m["fnr"])

    def ci95(arr):
        a = np.asarray(arr, dtype=np.float64)
        a = a[~np.isnan(a)]
        if len(a) == 0:
            return (np.nan, np.nan)
        return (float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5)))

    r_lo, r_hi = ci95(recs)
    p_lo, p_hi = ci95(precs)
    f_lo, f_hi = ci95(f1s)
    fn_lo, fn_hi = ci95(fnrs)
    return {
        "recall_ci_lo": r_lo, "recall_ci_hi": r_hi,
        "precision_ci_lo": p_lo, "precision_ci_hi": p_hi,
        "f1_ci_lo": f_lo, "f1_ci_hi": f_hi,
        "fnr_ci_lo": fn_lo, "fnr_ci_hi": fn_hi,
    }


def analyze_correlations_and_bootstrap(
    all_records_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    video_ids: list,
    boot_indices: np.ndarray,
):
    """
    Compute Spearman correlation between Recall and each of the 3 LPIPS measures over the 25 distorted conditions,
    plus bootstrap significance tests comparing |Spearman rho| between measures.
    """
    dist_summary = summary_df[summary_df["distortion"] != "clean"].copy().reset_index(drop=True)
    cond_keys = [(r["distortion"], int(r["level"])) for _, r in dist_summary.iterrows()]

    # Point estimates over 25 conditions
    measures = ["whole_lpips", "person_lpips", "saliency_lpips"]
    point_corrs = {}
    for m_col in measures:
        rho, pval = spearmanr(dist_summary[m_col].values, dist_summary["recall"].values)
        point_corrs[m_col] = {
            "spearman_rho": float(rho),
            "abs_rho": float(abs(rho)),
            "p_value": float(pval),
        }

    # Bootstrap over test videos for correlation differences & 95% CIs on Spearman rho
    # Pre-aggregate per-video TP/FN and LPIPS sums per condition for ultra-fast vectorized bootstrap
    n_cond = len(cond_keys)
    n_vid = len(video_ids)
    vid_to_idx = {v: i for i, v in enumerate(video_ids)}

    tp_mat = np.zeros((n_vid, n_cond), dtype=np.float64)
    fn_mat = np.zeros((n_vid, n_cond), dtype=np.float64)
    cnt_mat = np.zeros((n_vid, n_cond), dtype=np.float64)
    sum_whole = np.zeros((n_vid, n_cond), dtype=np.float64)
    sum_person = np.zeros((n_vid, n_cond), dtype=np.float64)
    sum_sal = np.zeros((n_vid, n_cond), dtype=np.float64)

    dist_only = all_records_df[all_records_df["distortion"] != "clean"]
    for c_idx, (d_name, lvl) in enumerate(cond_keys):
        sub = dist_only[(dist_only["distortion"] == d_name) & (dist_only["level"] == lvl)]
        for vid, grp in sub.groupby("video_id"):
            v_i = vid_to_idx[vid]
            yt = grp["gt"].values
            yp = grp["pred"].values
            tp_mat[v_i, c_idx] = np.sum((yt == 1) & (yp == 1))
            fn_mat[v_i, c_idx] = np.sum((yt == 1) & (yp == 0))
            cnt_mat[v_i, c_idx] = len(grp)
            sum_whole[v_i, c_idx] = grp["whole_lpips"].sum()
            sum_person[v_i, c_idx] = grp["person_lpips"].sum()
            sum_sal[v_i, c_idx] = grp["saliency_lpips"].sum()

    boot_rhos = {m: [] for m in measures}
    for b in range(boot_indices.shape[0]):
        sel = boot_indices[b]
        tot_tp = tp_mat[sel].sum(axis=0)
        tot_fn = fn_mat[sel].sum(axis=0)
        tot_cnt = cnt_mat[sel].sum(axis=0)
        denom = tot_tp + tot_fn
        if np.any(denom == 0):
            continue
        rec_b = tot_tp / denom
        w_b = sum_whole[sel].sum(axis=0) / tot_cnt
        p_b = sum_person[sel].sum(axis=0) / tot_cnt
        s_b = sum_sal[sel].sum(axis=0) / tot_cnt

        rw, _ = spearmanr(w_b, rec_b)
        rp, _ = spearmanr(p_b, rec_b)
        rs, _ = spearmanr(s_b, rec_b)
        if np.isnan(rw) or np.isnan(rp) or np.isnan(rs):
            continue
        boot_rhos["whole_lpips"].append(rw)
        boot_rhos["person_lpips"].append(rp)
        boot_rhos["saliency_lpips"].append(rs)

    comparisons = {}
    pairs = [
        ("person_lpips", "whole_lpips"),
        ("saliency_lpips", "whole_lpips"),
        ("person_lpips", "saliency_lpips"),
    ]
    for m1, m2 in pairs:
        a1 = np.abs(np.asarray(boot_rhos[m1]))
        a2 = np.abs(np.asarray(boot_rhos[m2]))
        diff = a1 - a2
        # Two-sided bootstrap p-value around 0
        p_two = float(2.0 * min(np.mean(diff >= 0.0), np.mean(diff <= 0.0)))
        comparisons[f"{m1}_vs_{m2}"] = {
            "point_abs_diff": float(point_corrs[m1]["abs_rho"] - point_corrs[m2]["abs_rho"]),
            "boot_ci_95": [float(np.percentile(diff, 2.5)), float(np.percentile(diff, 97.5))],
            "two_sided_p_value": min(1.0, p_two),
        }

    # Condition-level paired bootstrap (resampling the 25 conditions with replacement)
    cond_rng = np.random.RandomState(42)
    cond_boot_diffs = {f"{m1}_vs_{m2}": [] for m1, m2 in pairs}
    rec_c = dist_summary["recall"].values
    vecs = {m: dist_summary[m].values for m in measures}
    for _ in range(boot_indices.shape[0]):
        idx = cond_rng.randint(0, n_cond, size=n_cond)
        if np.std(rec_c[idx]) < 1e-12:
            continue
        rhos_c = {m: spearmanr(vecs[m][idx], rec_c[idx])[0] for m in measures}
        if any(np.isnan(v) for v in rhos_c.values()):
            continue
        for m1, m2 in pairs:
            cond_boot_diffs[f"{m1}_vs_{m2}"].append(abs(rhos_c[m1]) - abs(rhos_c[m2]))

    cond_comparisons = {}
    for k, arr in cond_boot_diffs.items():
        arr = np.asarray(arr)
        p_two = float(2.0 * min(np.mean(arr >= 0.0), np.mean(arr <= 0.0)))
        cond_comparisons[k] = {
            "boot_ci_95": [float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))],
            "two_sided_p_value": min(1.0, p_two),
        }

    return {
        "n_conditions": n_cond,
        "point_spearman": point_corrs,
        "video_bootstrap_abs_rho_diffs": comparisons,
        "condition_bootstrap_abs_rho_diffs": cond_comparisons,
    }


def make_plots(summary_df: pd.DataFrame, thresholds: dict, corr_res: dict, plot_dir: str, measure: str = "whole"):
    os.makedirs(plot_dir, exist_ok=True)
    clean_row = summary_df[summary_df["distortion"] == "clean"].iloc[0]
    clean_recall = float(clean_row["recall"])
    cutoff = 0.90 if clean_recall >= 0.90 else max(0.0, clean_recall - 0.10)

    dist_df = summary_df[summary_df["distortion"] != "clean"].copy()
    colors = {
        "gaussian_blur": "#1f77b4",
        "motion_blur": "#ff7f0e",
        "gaussian_noise": "#2ca02c",
        "low_light": "#9467bd",
        "h264": "#d62728",
    }

    # Plot 1: Recall vs LPIPS
    if measure == "all" and corr_res is not None and "person_lpips" in corr_res.get("point_spearman", {}):
        fig, axes = plt.subplots(1, 3, figsize=(16, 5), sharey=True)
        measure_titles = [
            ("whole_lpips", "Whole-Frame LPIPS"),
            ("person_lpips", "Person-Region LPIPS"),
            ("saliency_lpips", "Saliency-Weighted LPIPS"),
        ]
        plot_name = "recall_vs_3_lpips.png"
        suptitle = "Fall Recall vs. Three LPIPS Measures Across 5 Distortions (with 95% Video Bootstrap CI)"
        suptitle_fs = 13
    elif measure == "person":
        fig, ax_single = plt.subplots(1, 1, figsize=(9.2, 5.6))
        axes = [ax_single]
        measure_titles = [("person_lpips", "Person-Region LPIPS")]
        plot_name = "recall_vs_person_lpips.png"
        suptitle = "Fall Recall vs. Person-Region LPIPS Across 5 Distortions (with 95% Video Bootstrap CI)"
        suptitle_fs = 11.5
    else:
        fig, ax_single = plt.subplots(1, 1, figsize=(9.2, 5.6))
        axes = [ax_single]
        measure_titles = [("whole_lpips", "Whole-Frame LPIPS")]
        plot_name = "recall_vs_whole_lpips.png"
        suptitle = "Fall Recall vs. Whole-Frame LPIPS Across 5 Distortions (with 95% Video Bootstrap CI)"
        suptitle_fs = 11.5

    for ax, (m_col, m_label) in zip(axes, measure_titles):
        for d_name in DISTORTION_NAMES:
            sub = dist_df[dist_df["distortion"] == d_name].sort_values("level")
            x = np.concatenate([[0.0], sub[m_col].values])
            y = np.concatenate([[clean_recall], sub["recall"].values]) * 100.0
            y_lo = np.concatenate([[clean_row["recall_ci_lo"]], sub["recall_ci_lo"].values]) * 100.0
            y_hi = np.concatenate([[clean_row["recall_ci_hi"]], sub["recall_ci_hi"].values]) * 100.0

            ax.plot(x, y, marker="o", linewidth=2, color=colors[d_name], label=DIST_DISPLAY[d_name])
            ax.fill_between(x, y_lo, y_hi, color=colors[d_name], alpha=0.12)

        ax.axhline(cutoff * 100.0, color="black", linestyle="--", linewidth=1.2,
                   label=f"Failure Cutoff ({cutoff*100:.1f}%)")
        if corr_res is not None and m_col in corr_res.get("point_spearman", {}):
            rho = corr_res["point_spearman"][m_col]["spearman_rho"]
            pval = corr_res["point_spearman"][m_col]["p_value"]
            ax.set_title(f"{m_label}\nSpearman rho = {rho:.3f} (p={pval:.2e})")
        else:
            ax.set_title(m_label)
        ax.set_xlabel(m_label)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(-5, 105)

    axes[0].set_ylabel("Fall Recall (%)")
    axes[-1].legend(loc="lower left", fontsize=8)
    fig.suptitle(suptitle, fontsize=suptitle_fs)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, plot_name), dpi=200)
    plt.close(fig)

    # Plot 2: Failure Thresholds Comparison
    fig, ax = plt.subplots(figsize=(9, 5))
    x_pos = np.arange(len(DISTORTION_NAMES))
    if measure == "all":
        width = 0.25
        whole_vals, person_vals, sal_vals = [], [], []
        for d_name in DISTORTION_NAMES:
            t = thresholds["distortions"][d_name]
            if t["crossed_threshold"]:
                whole_vals.append(t["whole_lpips"])
                person_vals.append(t["person_lpips"])
                sal_vals.append(t["saliency_lpips"])
            else:
                whole_vals.append(np.nan)
                person_vals.append(np.nan)
                sal_vals.append(np.nan)
        ax.bar(x_pos - width, np.nan_to_num(whole_vals, nan=0.0), width, label="Whole-Frame LPIPS", color="#4c72b0")
        ax.bar(x_pos, np.nan_to_num(person_vals, nan=0.0), width, label="Person-Region LPIPS", color="#dd8452")
        ax.bar(x_pos + width, np.nan_to_num(sal_vals, nan=0.0), width, label="Saliency-Weighted LPIPS", color="#55a868")
    elif measure == "person":
        width = 0.45
        p_vals = [
            thresholds["distortions"][d]["person_lpips"] if thresholds["distortions"][d]["crossed_threshold"] else np.nan
            for d in DISTORTION_NAMES
        ]
        ax.bar(x_pos, np.nan_to_num(p_vals, nan=0.0), width, label="Person-Region LPIPS", color="#dd8452")
    else:
        width = 0.45
        whole_vals = [
            thresholds["distortions"][d]["whole_lpips"] if thresholds["distortions"][d]["crossed_threshold"] else np.nan
            for d in DISTORTION_NAMES
        ]
        ax.bar(x_pos, np.nan_to_num(whole_vals, nan=0.0), width, label="Whole-Frame LPIPS", color="#4c72b0")

    for idx, d_name in enumerate(DISTORTION_NAMES):
        if not thresholds["distortions"][d_name]["crossed_threshold"]:
            ax.text(idx, 0.02, "No Failure\n(<= L5)", ha="center", va="bottom", fontsize=8, fontweight="bold")

    ax.set_xticks(x_pos)
    ax.set_xticklabels([DIST_DISPLAY[d] for d in DISTORTION_NAMES], rotation=15, ha="right")
    ax.set_ylabel("Failure Threshold (LPIPS at Failure)")
    ax.set_title(f"Failure Thresholds per Distortion (Recall < {cutoff*100:.1f}%)")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "failure_thresholds.png"), dpi=200)
    plt.close(fig)

    # Plot 3: Precision, Recall, F1, FNR across L1..L5
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), sharex=True)
    panels = [
        ("recall", "Fall Recall (%)"),
        ("precision", "Precision (%)"),
        ("f1", "F1-Score (%)"),
        ("fnr", "False Negative Rate (%)"),
    ]
    for ax, (col, ylabel) in zip(axes.ravel(), panels):
        for d_name in DISTORTION_NAMES:
            sub = dist_df[dist_df["distortion"] == d_name].sort_values("level")
            levels = np.concatenate([[0], sub["level"].values])
            vals = np.concatenate([[clean_row[col]], sub[col].values]) * 100.0
            ax.plot(levels, vals, marker="o", linewidth=2, color=colors[d_name], label=DIST_DISPLAY[d_name])
        ax.set_xticks([0, 1, 2, 3, 4, 5])
        ax.set_xticklabels(["Clean", "L1", "L2", "L3", "L4", "L5"])
        ax.set_ylabel(ylabel)
        ax.set_ylim(-5, 105)
        ax.grid(True, alpha=0.3)
    axes[0, 1].legend(fontsize=8)
    level_label = "Person-Region LPIPS" if measure == "person" else "Whole-Frame LPIPS"
    fig.suptitle(f"Downstream Fall Detector Metrics Across Matched {level_label} Levels", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "distortion_metrics_curves.png"), dpi=200)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Evaluate FixedFallDetectorF across 5 calibrated distortions on Le2i test set.")
    parser.add_argument("--manifest", default="data/clean_clips_manifest.csv")
    parser.add_argument("--splits", default="data/splits.json")
    parser.add_argument("--checkpoint", default="models/fixed_f_model.pt")
    parser.add_argument("--calibrated", default=None,
                        help="Defaults to results/calibrated_params.json (whole/all) or results/calibrated_params_person.json (person).")
    parser.add_argument("--output-dir", default=None,
                        help="Defaults to results (whole/all) or results_person (person).")
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--max-clips", type=int, default=0, help="Optional limit for fast smoke test (0 = all test clips).")
    parser.add_argument("--measure", choices=["whole", "person", "all"], default="whole",
                        help="'whole': Whole-Frame LPIPS; 'person': Person-Region LPIPS; 'all': Whole + Person + Saliency & Spearman comparison.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.calibrated is None:
        args.calibrated = "results/calibrated_params_person.json" if args.measure == "person" else "results/calibrated_params.json"
    if args.output_dir is None:
        args.output_dir = "results_person" if args.measure == "person" else "results"

    os.makedirs(args.output_dir, exist_ok=True)
    with open(args.calibrated, "r", encoding="utf-8") as f:
        cal_data = json.load(f)

    df = pd.read_csv(args.manifest)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)
    if args.max_clips > 0:
        # Keep all fall clips and sample non-fall clips round-robin across all videos
        fall_sub = test_df[test_df["class_label"] == 1]
        nf_sub = test_df[test_df["class_label"] == 0]
        n_nf = max(1, args.max_clips - len(fall_sub))
        nf_picked = []
        grouped_nf = [g.reset_index(drop=True) for _, g in nf_sub.groupby("video_id", sort=True)]
        row_i = 0
        while len(nf_picked) < min(n_nf, len(nf_sub)):
            added = False
            for g in grouped_nf:
                if row_i < len(g) and len(nf_picked) < n_nf:
                    nf_picked.append(g.iloc[row_i])
                    added = True
            if not added:
                break
            row_i += 1
        test_df = pd.concat([fall_sub, pd.DataFrame(nf_picked)], ignore_index=True)

    print(f"Loaded {len(test_df)} TEST clips across {test_df['video_id'].nunique()} videos "
          f"({(test_df['class_label']==1).sum()} Fall, {(test_df['class_label']==0).sum()} Non-fall).", flush=True)

    # Preload lossless test clips into RAM (~18MB per 12 clips, ~450MB for all 287 clips)
    test_clips = []
    for _, row in test_df.iterrows():
        clip_path = str(row["clip_path"]).replace("\\", "/")
        npz = np.load(clip_path)
        test_clips.append({
            "clip_id": row["clip_id"],
            "video_id": row["video_id"],
            "start_frame": int(row["start_frame"]),
            "end_frame": int(row["end_frame"]),
            "gt": int(row["class_label"]),
            "frames": npz["frames"],
            "bboxes": npz["bboxes"],
        })

    # Preload full continuous 224x224 RGB videos for camera-level / stream-level distortions
    with open(args.splits, "r", encoding="utf-8") as f:
        vid_meta = json.load(f)["videos"]
    full_test_videos = {}
    for vid in sorted(test_df["video_id"].unique().tolist()):
        v_info = vid_meta[vid]
        fps = 25.0 if "Coffee" in v_info["subset"] else 24.0
        v_path = str(v_info["video_path"]).replace("\\", "/")
        full_test_videos[vid] = (read_video_frames_rgb(v_path, target_size=(224, 224)), fps)

    detector = FixedFallDetectorF(checkpoint_path=args.checkpoint, threshold=0.5)
    lpips_calc = ThreeLPIPSCalculator(net="alex")

    video_ids = sorted(test_df["video_id"].unique().tolist())
    rng = np.random.RandomState(args.seed)
    boot_indices = rng.randint(0, len(video_ids), size=(args.n_boot, len(video_ids)))

    all_records = []
    summary_rows = []

    # 1. Clean baseline
    primary_col = "person_lpips" if args.measure == "person" else "whole_lpips"
    print("\n[0/25] Evaluating Clean baseline...", flush=True)
    clean_records = []
    for clip in test_clips:
        out = detector.predict(clip["frames"], is_rgb=True)
        clean_rec_row = {
            "distortion": "clean",
            "level": 0,
            "target_lpips": 0.0,
            "param": 0.0,
            "clip_id": clip["clip_id"],
            "video_id": clip["video_id"],
            "gt": clip["gt"],
            "pred": out["pred_label"],
            "prob_fall": out["prob_fall"],
            primary_col: 0.0,
        }
        if args.measure == "all":
            clean_rec_row["person_lpips"] = 0.0
            clean_rec_row["saliency_lpips"] = 0.0
        clean_records.append(clean_rec_row)
    all_records.extend(clean_records)
    cdf = pd.DataFrame(clean_records)
    cm = compute_metrics_from_arrays(cdf["gt"].values, cdf["pred"].values)
    cci = video_cluster_bootstrap_ci(cdf, video_ids, boot_indices)
    clean_sum_row = {
        "distortion": "clean", "level": 0, "target_lpips": 0.0, "param": 0.0,
        primary_col: 0.0,
        **cm, **cci,
    }
    if args.measure == "all":
        clean_sum_row["person_lpips"] = 0.0
        clean_sum_row["saliency_lpips"] = 0.0
    summary_rows.append(clean_sum_row)
    print(f"  Clean -> Recall: {cm['recall']*100:.2f}% [{cci['recall_ci_lo']*100:.1f}, {cci['recall_ci_hi']*100:.1f}], "
          f"Prec: {cm['precision']*100:.2f}%, F1: {cm['f1']*100:.2f}%, FNR: {cm['fnr']*100:.2f}%", flush=True)

    # 2. All 25 distorted conditions (5 distortions x 5 calibrated levels)
    cond_counter = 0
    for dist_name in DISTORTION_NAMES:
        for lvl_info in cal_data["distortions"][dist_name]:
            cond_counter += 1
            lvl = int(lvl_info["level"])
            target = float(lvl_info["target_lpips"])
            param = float(lvl_info["param"])

            cond_records = []
            dist_full_videos = None
            if dist_name in FULL_VIDEO_DISTORTIONS:
                dist_full_videos = {}
                for vid, (v_frames, fps) in full_test_videos.items():
                    vid_seed = (args.seed + zlib.crc32(f"{vid}_L{lvl}".encode("utf-8"))) & 0x7FFFFFFF
                    if dist_name == "h264":
                        dist_full_videos[vid] = apply_h264(v_frames, param, seed=vid_seed, fps=fps)
                    else:
                        dist_full_videos[vid] = apply_distortion(v_frames, dist_name, param, seed=vid_seed)

            for clip in test_clips:
                if dist_full_videos is not None:
                    d_frames = dist_full_videos[clip["video_id"]][clip["start_frame"] - 1 : clip["end_frame"]]
                else:
                    clip_seed = (args.seed + zlib.crc32(f"{clip['clip_id']}_L{lvl}".encode("utf-8"))) & 0x7FFFFFFF
                    d_frames = apply_distortion(clip["frames"], dist_name, param, seed=clip_seed)

                if args.measure == "all":
                    l_vals = lpips_calc.compute_all(clip["frames"], d_frames, clip["bboxes"])
                elif args.measure == "person":
                    l_vals = {"person_lpips": lpips_calc.compute_person_region(clip["frames"], d_frames, clip["bboxes"])}
                else:
                    l_vals = {"whole_lpips": lpips_calc.compute_whole_only(clip["frames"], d_frames)}
                out = detector.predict(d_frames, is_rgb=True)
                cond_records.append({
                    "distortion": dist_name,
                    "level": lvl,
                    "target_lpips": target,
                    "param": param,
                    "clip_id": clip["clip_id"],
                    "video_id": clip["video_id"],
                    "gt": clip["gt"],
                    "pred": out["pred_label"],
                    "prob_fall": out["prob_fall"],
                    **l_vals,
                })

            all_records.extend(cond_records)
            kdf = pd.DataFrame(cond_records)
            km = compute_metrics_from_arrays(kdf["gt"].values, kdf["pred"].values)
            kci = video_cluster_bootstrap_ci(kdf, video_ids, boot_indices)
            prim_m = float(kdf[primary_col].mean())
            sum_row = {
                "distortion": dist_name, "level": lvl, "target_lpips": target, "param": param,
                primary_col: prim_m,
                **km, **kci,
            }
            lpips_msg = f"{'person' if primary_col == 'person_lpips' else 'whole'}={prim_m:.3f}"
            if args.measure == "all":
                p_m = float(kdf["person_lpips"].mean())
                s_m = float(kdf["saliency_lpips"].mean())
                sum_row["person_lpips"] = p_m
                sum_row["saliency_lpips"] = s_m
                lpips_msg += f", person={p_m:.3f}, sal={s_m:.3f}"
            summary_rows.append(sum_row)
            print(
                f"[{cond_counter:2d}/25] {dist_name} L{lvl} (param={param:.3f}, {lpips_msg}) "
                f"-> Rec={km['recall']*100:.1f}% [{kci['recall_ci_lo']*100:.1f},{kci['recall_ci_hi']*100:.1f}] "
                f"Prec={km['precision']*100:.1f}% F1={km['f1']*100:.1f}% FNR={km['fnr']*100:.1f}%",
                flush=True,
            )

    all_df = pd.DataFrame(all_records)
    summary_df = pd.DataFrame(summary_rows)
    all_df.to_csv(os.path.join(args.output_dir, "test_per_clip_predictions.csv"), index=False)
    summary_df.to_csv(os.path.join(args.output_dir, "condition_summary.csv"), index=False)

    # 3. Failure Thresholds per distortion
    clean_rec = float(summary_df.loc[summary_df["distortion"] == "clean", "recall"].iloc[0])
    cutoff = 0.90 if clean_rec >= 0.90 else max(0.0, clean_rec - 0.10)
    thresholds = {
        "clean_recall": clean_rec,
        "failure_recall_cutoff": cutoff,
        "rule": "first level where recall < 0.90 (or < clean_recall - 0.10 if clean_recall < 0.90)",
        "distortions": {},
    }
    print(f"\n=== Failure Thresholds (cutoff recall < {cutoff*100:.2f}%) ===")
    for d_name in DISTORTION_NAMES:
        sub = summary_df[summary_df["distortion"] == d_name].sort_values("level")
        failed = sub[sub["recall"] < cutoff]
        if len(failed) > 0:
            first = failed.iloc[0]
            t_entry = {
                "crossed_threshold": True,
                "level": int(first["level"]),
                "target_lpips": float(first["target_lpips"]),
                "param": float(first["param"]),
                primary_col: float(first[primary_col]),
                "recall_at_threshold": float(first["recall"]),
            }
            if args.measure == "all":
                t_entry["person_lpips"] = float(first["person_lpips"])
                t_entry["saliency_lpips"] = float(first["saliency_lpips"])
            thresholds["distortions"][d_name] = t_entry
            print(
                f"  {d_name:16s}: Fails at L{int(first['level'])} (param={first['param']:.3f}, "
                f"{primary_col}={first[primary_col]:.3f}, recall={first['recall']*100:.1f}%)"
            )
        else:
            thresholds["distortions"][d_name] = {
                "crossed_threshold": False,
                "min_recall_observed": float(sub["recall"].min()),
            }
            print(f"  {d_name:16s}: Never crossed threshold (min recall={sub['recall'].min()*100:.1f}% up to L5)")

    with open(os.path.join(args.output_dir, "failure_thresholds.json"), "w", encoding="utf-8") as f:
        json.dump(thresholds, f, indent=2)

    # 4. Spearman Correlation (3-measure comparison only when --measure all)
    if args.measure == "all":
        corr_res = analyze_correlations_and_bootstrap(all_df, summary_df, video_ids, boot_indices)
        with open(os.path.join(args.output_dir, "lpips_correlation_comparison.json"), "w", encoding="utf-8") as f:
            json.dump(corr_res, f, indent=2)

        print("\n=== Spearman Correlation Comparison Over 25 Conditions ===")
        for m_col, stats in corr_res["point_spearman"].items():
            print(f"  {m_col:16s}: rho = {stats['spearman_rho']:+.4f} (|rho|={stats['abs_rho']:.4f}, p={stats['p_value']:.3e})")
        for k, diff in corr_res["video_bootstrap_abs_rho_diffs"].items():
            print(f"  Video-boot diff {k}: {diff['point_abs_diff']:+.4f}, 95% CI [{diff['boot_ci_95'][0]:+.4f}, {diff['boot_ci_95'][1]:+.4f}], p={diff['two_sided_p_value']:.4f}")
    else:
        dist_only = summary_df[summary_df["distortion"] != "clean"]
        rho_val, p_val = spearmanr(dist_only[primary_col].values, dist_only["recall"].values)
        corr_res = {"point_spearman": {primary_col: {"spearman_rho": float(rho_val), "abs_rho": float(abs(rho_val)), "p_value": float(p_val)}}}
        print(f"\n=== {primary_col} Spearman Correlation ===\n  {primary_col}: rho = {rho_val:+.4f} (p={p_val:.3e})")

    # 5. Plots
    plot_dir = os.path.join(args.output_dir, "plots")
    make_plots(summary_df, thresholds, corr_res, plot_dir, measure=args.measure)
    print(f"\nSaved plots and tables to {args.output_dir}/", flush=True)


if __name__ == "__main__":
    main()
