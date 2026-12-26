"""
Qualitative figure: one test fall clip under clean and the five distortions.

Distortions are regenerated exactly as in evaluate_proposal.py (same calibrated
parameters, seeds, full-video vs per-clip application, H.264 on the whole video),
so the panels show the frames the detector actually received. Clip-level LPIPS
and P(fall) are read from the saved evaluation CSV, not recomputed.

Outputs (report/fig/):
  distortion_examples.pdf/.png  L3 (matched whole-frame LPIPS): full frame + person zoom
  distortion_examples_slide.png same figure, 9 in wide with larger text, for the slides
  distortion_grid.pdf/.png      L1 / L3 / L5 for all five distortions (for slides)

Usage:
  python make_distortion_figure.py
  python make_distortion_figure.py --clip-id Coffee_room_01_video_23_c013 --frame 8
"""
import argparse
import json
import os
import zlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from clip_extractor import get_video_dimensions, parse_per_frame_bboxes, read_video_frames_rgb
from distortions import apply_distortion, apply_h264

FULL_VIDEO_DISTORTIONS = {"gaussian_blur", "gaussian_noise", "low_light", "h264"}  # as in evaluate_proposal.py
ORDER = ["gaussian_blur", "motion_blur", "gaussian_noise", "low_light", "h264"]
TITLES = {
    "clean": "Clean",
    "gaussian_blur": "Gaussian blur",
    "motion_blur": "Motion blur",
    "gaussian_noise": "Gaussian noise",
    "low_light": "Low light",
    "h264": "H.264",
}
PARAM_FMT = {
    "gaussian_blur": lambda p: rf"$\sigma$={p:.2f}",
    "motion_blur": lambda p: rf"$\ell$={p:.1f}",
    "gaussian_noise": lambda p: rf"$\sigma$={p:.1f}",
    "low_light": lambda p: rf"$s$={p:.3f}",
    "h264": lambda p: f"CRF {int(round(p))}",
}


def distorted_clip(full_frames, fps, video_id, clip_id, start, end, dist, lvl, param, seed=42):
    """Reproduce evaluate_proposal.py lines 500-515 for a single clip."""
    if dist in FULL_VIDEO_DISTORTIONS:
        vid_seed = (seed + zlib.crc32(f"{video_id}_L{lvl}".encode("utf-8"))) & 0x7FFFFFFF
        if dist == "h264":
            full = apply_h264(full_frames, param, seed=vid_seed, fps=fps)
        else:
            full = apply_distortion(full_frames, dist, param, seed=vid_seed)
        return full[start - 1:end]
    clip_seed = (seed + zlib.crc32(f"{clip_id}_L{lvl}".encode("utf-8"))) & 0x7FFFFFFF
    return apply_distortion(full_frames[start - 1:end], dist, param, seed=clip_seed)


def person_crop(img, box, margin=0.15):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    x1, x2 = max(0, int(x1 - margin * w)), min(img.shape[1], int(np.ceil(x2 + margin * w)))
    y1, y2 = max(0, int(y1 - margin * h)), min(img.shape[0], int(np.ceil(y2 + margin * h)))
    return img[y1:y2, x1:x2]


def show(ax, img, aspect):
    # Frames are 224x224 (stretched from 320x240); display them at the original aspect ratio
    # with nearest-neighbour upsampling so that no artifact is smoothed away.
    ax.imshow(img, interpolation="nearest", aspect=aspect)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def label(ax, row, two_lines=False, fontsize=7.5, color="black", miss="#c0392b"):
    if row is None:
        return
    ok = row["pred"] == 1
    sep = "\n" if two_lines else "   "
    txt = f"LPIPS {row['whole_lpips']:.2f}{sep}P(fall) {row['prob_fall']:.2f}"
    ax.set_xlabel(txt, fontsize=fontsize, color=color if ok else miss,
                  fontweight="normal" if ok else "bold", labelpad=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip-id", default="Coffee_room_01_video_23_c013")
    ap.add_argument("--frame", type=int, default=8, help="index (0-15) of the frame shown")
    ap.add_argument("--params", default="results_workstation/calibrated_params.json")
    ap.add_argument("--predictions", default="results_3metrics_workstation/test_per_clip_predictions.csv")
    ap.add_argument("--out-dir", default="report/fig")
    args = ap.parse_args()

    splits = json.load(open("data/splits.json", encoding="utf-8"))
    man = pd.read_csv("data/clean_clips_manifest.csv")
    clip = man[man.clip_id == args.clip_id].iloc[0]
    vid = clip.video_id
    vinfo = splits["videos"][vid]
    v_path = vinfo["video_path"].replace("\\", "/")
    a_path = vinfo["annotation_path"].replace("\\", "/")
    fps = 25.0 if "Coffee" in vinfo["subset"] else 24.0
    start, end = int(clip.start_frame), int(clip.end_frame)

    full = read_video_frames_rgb(v_path, target_size=(224, 224))
    ow, oh = get_video_dimensions(v_path)
    boxes = parse_per_frame_bboxes(a_path, ow, oh, 224, 224)
    box = boxes[start + args.frame]  # annotation frames are 1-based
    aspect = (224 / ow) / (224 / oh)  # pixel aspect that restores the original W:H

    params = json.load(open(args.params))["distortions"]
    preds = pd.read_csv(args.predictions)
    preds = preds[preds.clip_id == args.clip_id].set_index(["distortion", "level"])

    def get(dist, lvl):
        if dist == "clean":
            return full[start - 1:end][args.frame], preds.loc[("clean", 0)]
        p = params[dist][lvl - 1]["param"]
        frames = distorted_clip(full, fps, vid, args.clip_id, start, end, dist, lvl, p)
        return frames[args.frame], preds.loc[(dist, lvl)]

    os.makedirs(args.out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8})

    # ---- Figure 1: matched whole-frame LPIPS (L3), full frame + person zoom ----
    # "report": 7 in wide for a two-column paper; "slide": 9 in wide, larger Arial text on the
    # deck's #FAFAFA background, for the presentation.
    styles = {
        "report": dict(suffix="", size=(7.0, 2.45), fs=8, lfs=7.5, font="DejaVu Sans",
                       bg="white", fg="black", miss="#c0392b", dpi=300, exts=("pdf", "png")),
        "slide": dict(suffix="_slide", size=(9.0, 3.45), fs=12, lfs=11, font="Arial",
                      bg="#FAFAFA", fg="#1F2933", miss="#C4561C", dpi=250, exts=("png",)),
    }
    cols = ["clean"] + ORDER
    for st in styles.values():
        with plt.rc_context({"font.family": st["font"], "text.color": st["fg"],
                             "axes.labelcolor": st["fg"], "axes.titlecolor": st["fg"]}):
            fig, axes = plt.subplots(2, 6, figsize=st["size"], facecolor=st["bg"])
            for j, d in enumerate(cols):
                img, row = get("clean", 0) if d == "clean" else get(d, 3)
                title = TITLES[d] if d == "clean" else f"{TITLES[d]}\n{PARAM_FMT[d](params[d][2]['param'])}"
                if d == "clean":
                    title += "\n "
                show(axes[0, j], img, aspect)
                axes[0, j].set_title(title, fontsize=st["fs"], pad=3)
                show(axes[1, j], person_crop(img, box), aspect)
                label(axes[1, j], row, two_lines=True, fontsize=st["lfs"], color=st["fg"], miss=st["miss"])
            axes[0, 0].set_ylabel("Frame", fontsize=st["fs"])
            axes[1, 0].set_ylabel("Person", fontsize=st["fs"])
            fig.subplots_adjust(left=0.04, right=0.995, top=0.86, bottom=0.12, wspace=0.05, hspace=0.12)
            for ext in st["exts"]:
                fig.savefig(os.path.join(args.out_dir, f"distortion_examples{st['suffix']}.{ext}"),
                            dpi=st["dpi"], bbox_inches="tight", facecolor=st["bg"])
            plt.close(fig)

    # ---- Figure 2: L1 / L3 / L5 grid (slides / appendix) ----
    levels = [1, 3, 5]
    fig = plt.figure(figsize=(11.0, 4.9))
    gs = fig.add_gridspec(3, 7, width_ratios=[1.1, 0.22, 1, 1, 1, 1, 1], wspace=0.05, hspace=0.28)
    ax = fig.add_subplot(gs[1, 0])
    img, row = get("clean", 0)
    show(ax, img, aspect)
    ax.set_title("Clean", fontsize=10)
    label(ax, row)
    for i, lvl in enumerate(levels):
        for j, d in enumerate(ORDER):
            ax = fig.add_subplot(gs[i, j + 2])
            img, row = get(d, lvl)
            show(ax, img, aspect)
            if i == 0:
                ax.set_title(TITLES[d], fontsize=10)
            label(ax, row)
            ax.text(0.02, 0.97, PARAM_FMT[d](params[d][lvl - 1]["param"]), transform=ax.transAxes,
                    fontsize=7, va="top", color="white",
                    bbox=dict(boxstyle="round,pad=0.15", fc="black", alpha=0.55, lw=0))
            if j == 0:
                ax.set_ylabel(f"L{lvl}\n(target {params[d][lvl - 1]['target_lpips']:.2f})", fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(args.out_dir, f"distortion_grid.{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures for {args.clip_id} (frame {args.frame}) to {args.out_dir}/")


if __name__ == "__main__":
    main()
