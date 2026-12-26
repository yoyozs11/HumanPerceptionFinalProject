"""
Figures 1-3 of the written report.

Outputs (<out-dir>, default report/fig/):
  pipeline.pdf                Fig. 1  study overview
  distortion_examples_v2.pdf  Fig. 2  one test fall clip under all five distortions at L3
  per_clip_misses.pdf         Fig. 3  P(fall) of every test fall clip under H.264 and motion blur

Fig. 1 needs no data and Fig. 3 only the saved per-clip predictions. Fig. 2 regenerates the
distorted frames (see make_distortion_figure.py), so it also needs ffmpeg and the raw Le2i videos.

Usage (from the repository root):
  python make_report_figures.py
  python make_report_figures.py --only pipeline misses
"""
import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch


def make_pipeline(out_path):
    """Fig. 1: calibration (orange), evaluation (grey), research questions (blue)."""
    ink = "#1F2933"
    grey, orange, blue = ("#EEF1F5", "#9AA5B1"), ("#FFF3E0", "#E0A458"), ("#E6F0FA", "#6A9BC9")
    width, height = 7.0, 1.86
    h = 0.5                              # box height
    top, mid, low = 1.33, 0.68, 0.03     # bottom edge of each row

    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 6.6, "pdf.fonttype": 42}):
        fig = plt.figure(figsize=(width, height))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(0, width)
        ax.set_ylim(0, height)
        ax.axis("off")

        def box(x, y, w, title, text, colors=grey):
            ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.05",
                                        fc=colors[0], ec=colors[1], lw=0.7))
            n_lines = text.count("\n") + 1
            text_top = y + h / 2 + (0.13 + 0.108 * n_lines) / 2
            ax.text(x + w / 2, text_top - 0.065, title, ha="center", va="center",
                    fontweight="bold", color=ink, fontsize=7)
            ax.text(x + w / 2, text_top - 0.15, text, ha="center", va="top", color=ink,
                    linespacing=1.2, fontsize=6.2)

        def arrow(start, end):
            ax.annotate("", xy=end, xytext=start,
                        arrowprops=dict(arrowstyle="-|>", lw=0.9, color="#52606D",
                                        shrinkA=0, shrinkB=0, mutation_scale=7))

        box(0.05, top, 1.3, "Training clips", "30 clips\n(15 fall, 15 non-fall)", orange)
        box(1.8, top, 3.0, "LPIPS calibration",
            "set each parameter so that mean LPIPS = 0.08, …, 0.40 (L1–L5)\n"
            "on the whole frame (Exp. A, B) or the person region (Exp. C)", orange)
        box(0.05, mid, 1.3, "Clean test clips", "287 clips, 21 falls\n16 frames, 224×224")
        box(1.8, mid, 1.62, "5 distortions × 5 levels", "Gaussian blur, motion blur,\nnoise, low light, H.264")
        box(3.87, mid, 1.35, "Frozen detector", "UniFormer-S, fine-tuned\non clean clips")
        box(5.67, mid, 1.28, "Fall recall", "fails if below 90%\n(RQ1, RQ2)", blue)
        box(1.8, low, 1.62, "Degradation measures", "whole-frame, person-region,\nsaliency-weighted LPIPS")
        box(5.67, low, 1.28, "Spearman ρ", "over 25 conditions\n(RQ3)", blue)

        arrow((1.35, top + h / 2), (1.8, top + h / 2))
        arrow((2.61, top), (2.61, mid + h))
        ax.text(2.67, (top + mid + h) / 2, "parameters", va="center", fontsize=6, color="#52606D")
        arrow((1.35, mid + h / 2), (1.8, mid + h / 2))
        arrow((3.42, mid + h / 2), (3.87, mid + h / 2))
        arrow((5.22, mid + h / 2), (5.67, mid + h / 2))
        arrow((2.61, mid), (2.61, low + h))
        arrow((3.42, low + h / 2), (5.67, low + h / 2))
        arrow((6.31, mid), (6.31, low + h))
        fig.savefig(out_path)
        plt.close(fig)


def make_examples(out_path, clip_id="Coffee_room_01_video_23_c013", frame=8, level=3):
    """Fig. 2: whole frame and person region of one test fall clip at a matched whole-frame level."""
    import make_distortion_figure as mdf

    with open("data/splits.json", encoding="utf-8") as f:
        videos = json.load(f)["videos"]
    with open("results_workstation/calibrated_params.json", encoding="utf-8") as f:
        params = json.load(f)["distortions"]
    manifest = pd.read_csv("data/clean_clips_manifest.csv")
    clip = manifest[manifest.clip_id == clip_id].iloc[0]
    video = videos[clip.video_id]
    video_path = video["video_path"].replace("\\", "/")
    ann_path = video["annotation_path"].replace("\\", "/")
    fps = 25.0 if "Coffee" in video["subset"] else 24.0
    start, end = int(clip.start_frame), int(clip.end_frame)

    full = mdf.read_video_frames_rgb(video_path, target_size=(224, 224))
    orig_w, orig_h = mdf.get_video_dimensions(video_path)
    person_box = mdf.parse_per_frame_bboxes(ann_path, orig_w, orig_h, 224, 224)[start + frame]
    aspect = (224 / orig_w) / (224 / orig_h)
    preds = pd.read_csv("results_3metrics_workstation/test_per_clip_predictions.csv")
    preds = preds[preds.clip_id == clip_id].set_index(["distortion", "level"])

    with plt.rc_context({"font.family": "DejaVu Sans"}):
        fig, axes = plt.subplots(2, 6, figsize=(7.0, 680 / 300), facecolor="white")
        for j, dist in enumerate(["clean"] + mdf.ORDER):
            if dist == "clean":
                img, row, title = full[start - 1:end][frame], preds.loc[("clean", 0)], "Clean\n "
            else:
                p = params[dist][level - 1]["param"]
                img = mdf.distorted_clip(full, fps, clip.video_id, clip_id, start, end, dist, level, p)[frame]
                row, title = preds.loc[(dist, level)], f"{mdf.TITLES[dist]}\n{mdf.PARAM_FMT[dist](p)}"
            mdf.show(axes[0, j], img, aspect)
            axes[0, j].set_title(title, fontsize=8, pad=3)
            mdf.label(axes[0, j], row, two_lines=True)
            mdf.show(axes[1, j], mdf.person_crop(img, person_box), aspect)
        axes[0, 0].set_ylabel("Whole frame", fontsize=7.5)
        axes[1, 0].set_ylabel("Person region", fontsize=7.5)
        fig.subplots_adjust(left=0.026, right=0.998, top=0.87, bottom=0.0, wspace=0.05, hspace=0.20)
        fig.savefig(out_path, dpi=300, facecolor="white")
        plt.close(fig)


def make_misses(out_path):
    """Fig. 3: detector output for the 21 test fall clips; a cross marks a missed fall."""
    sources = {"Whole-frame calibration": "results_workstation",
               "Person-region calibration": "results_person_workstation"}
    falls = {}
    for name, folder in sources.items():
        df = pd.read_csv(f"{folder}/test_per_clip_predictions.csv")
        falls[name] = df[df["gt"] == 1]
    conditions = [(d, lvl) for d in ("h264", "motion_blur") for lvl in (3, 4, 5)]

    # Sort clips by total misses over both calibrations, ties by lower mean P(fall).
    misses = sum(d[d.pred == 0].groupby("clip_id").size().reindex(d.clip_id.unique(), fill_value=0)
                 for d in falls.values())
    mean_prob = sum(d[d.distortion.isin(["h264", "motion_blur"])].groupby("clip_id").prob_fall.mean()
                    for d in falls.values())
    order = sorted(misses.index, key=lambda c: (-misses[c], mean_prob[c]))
    n = len(order)

    cmap = LinearSegmentedColormap.from_list("miss", ["#8c1d18", "#e8998d", "#fbeae6", "#ffffff"])
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 6.5, "pdf.fonttype": 42}):
        fig, axes = plt.subplots(2, 1, figsize=(3.3, 2.35), sharex=True)
        for ax, (name, df) in zip(axes, falls.items()):
            table = df.set_index(["distortion", "level", "clip_id"])
            prob = np.array([[table.prob_fall[(d, lvl, c)] for c in order] for d, lvl in conditions])
            missed = np.array([[table.pred[(d, lvl, c)] == 0 for c in order] for d, lvl in conditions])
            im = ax.pcolormesh(np.arange(n + 1), np.arange(7), prob, cmap=cmap, vmin=0, vmax=1,
                               edgecolors="#d0d0d0", linewidth=0.4)
            for i, j in zip(*np.where(missed)):
                ax.text(j + 0.5, i + 0.53, "×", ha="center", va="center", fontsize=7.5, fontweight="bold",
                        color="white" if prob[i, j] < 0.3 else "black")
            ax.set_ylim(6, 0)
            ax.set_yticks(np.arange(6) + 0.5, ["L3", "L4", "L5"] * 2)
            ax.tick_params(length=0, pad=2)
            ax.axhline(3, color="#333", lw=0.9)
            ax.set_title(name, fontsize=7, pad=3, loc="left")
            ax.text(-2.3, 1.5, "H.264", rotation=90, ha="center", va="center")
            ax.text(-2.3, 4.5, "Motion\nblur", rotation=90, ha="center", va="center", linespacing=0.95)
            for spine in ax.spines.values():
                spine.set_linewidth(0.5)
            ax.plot([3, 3], [0, 6], color="#333", lw=0.9, ls="--")
            print(f"  {name}: {missed.sum()} misses, {missed[:, :3].sum()} in the first three clips")
        axes[1].set_xticks(np.arange(n) + 0.5, [str(i + 1) for i in range(n)], fontsize=5.5)
        axes[1].set_xlabel("Test fall clip (sorted by number of misses)", labelpad=2)
        fig.subplots_adjust(left=0.13, right=0.87, top=0.94, bottom=0.13, hspace=0.24)
        cax = fig.add_axes([0.895, 0.13, 0.022, 0.81])
        cbar = fig.colorbar(im, cax=cax)
        cbar.outline.set_linewidth(0.4)
        cbar.ax.tick_params(length=1.5, width=0.4, labelsize=5.5, pad=1.5)
        cbar.set_label("P(fall)", labelpad=1)
        fig.savefig(out_path)
        plt.close(fig)


FIGURES = {
    "pipeline": ("pipeline.pdf", make_pipeline),
    "examples": ("distortion_examples_v2.pdf", make_examples),
    "misses": ("per_clip_misses.pdf", make_misses),
}


def main():
    parser = argparse.ArgumentParser(description="Generate Figures 1-3 of the written report.")
    parser.add_argument("--only", nargs="+", choices=list(FIGURES), default=list(FIGURES))
    parser.add_argument("--out-dir", default="report/fig")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    for key in args.only:
        filename, make = FIGURES[key]
        out_path = os.path.join(args.out_dir, filename)
        make(out_path)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
