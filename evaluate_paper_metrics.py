import os
import sys
import json
import torch
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(BASE_DIR)
sys.path.append(os.path.join(BASE_DIR, "transformer-based-fall-detection"))

from fixed_f_model import FixedFallDetectorF

device = "cuda" if torch.cuda.is_available() else "cpu"

def evaluate():
    print(f"Running Paper Metrics Evaluation on {device}...")
    manifest_path = os.path.join(BASE_DIR, "data", "clean_clips_manifest.csv")
    splits_path = os.path.join(BASE_DIR, "data", "splits.json")

    with open(splits_path, "r", encoding="utf-8") as f:
        splits = json.load(f)
    test_vids = set(splits["test"])
    print(f"Total test videos in splits.json: {len(test_vids)}")

    df_manifest = pd.read_csv(manifest_path)
    test_clips = df_manifest[df_manifest["split"] == "test"].copy().reset_index(drop=True)
    print(f"Total clean clips in test set: {len(test_clips)}")

    ckpt_path = os.path.join(BASE_DIR, "models", "fixed_f_model.pt")
    model_f = FixedFallDetectorF(checkpoint_path=ckpt_path, device=device)

    results = []
    print("Running inference across test clips...")
    for idx, row in test_clips.iterrows():
        clip_path = str(row["clip_path"]).replace("\\", "/")
        gt = int(row["class_label"])
        vid_id = row["video_id"]
        clip_id = row["clip_id"]

        out = model_f.predict(clip_path)
        pred = out["pred_label"]
        p_fall = out["prob_fall"]
        p_nonfall = out["prob_nonfall"]

        results.append({
            "video_id": vid_id,
            "clip_id": clip_id,
            "gt": gt,
            "pred": pred,
            "p_fall": p_fall,
            "p_nonfall": p_nonfall
        })

    res_df = pd.DataFrame(results)

    # 1. Clip-Level Evaluation
    clip_y_true = res_df["gt"].values
    clip_y_pred = res_df["pred"].values

    clip_acc = accuracy_score(clip_y_true, clip_y_pred)
    clip_prec, clip_rec, clip_f1, _ = precision_recall_fscore_support(clip_y_true, clip_y_pred, average="binary")
    tn, fp, fn, tp = confusion_matrix(clip_y_true, clip_y_pred).ravel()

    print("\n======================================================")
    print("  Method A: Clip-Level Evaluation (test_by_clip)      ")
    print("======================================================")
    print(f"Clips: {len(res_df)} (Fall clips: {sum(clip_y_true==1)}, Non-fall clips: {sum(clip_y_true==0)})")
    print(f"Confusion Matrix: TP={tp}, FP={fp}, TN={tn}, FN={fn}")
    print(f"Accuracy:    {clip_acc*100:.2f}%")
    print(f"Recall:      {clip_rec*100:.2f}%")
    print(f"Precision:   {clip_prec*100:.2f}%")
    print(f"Specificity: {tn/(tn+fp)*100:.2f}%")
    print(f"F1-score:    {clip_f1*100:.2f}%")

    # 2. Video-Level Evaluation (Paper Table 7 / model.test)
    v_tp, v_fp, v_tn, v_fn = 0, 0, 0, 0
    vid_stats = []

    for vid_id, grp in res_df.groupby("video_id"):
        vid_has_fall = (grp["gt"] == 1).any()
        any_fall_pred = (grp["pred"] == 1).any()

        if vid_has_fall:
            fall_clips = grp[grp["gt"] == 1]
            fall_detected = (fall_clips["pred"] == 1).any()
            if fall_detected:
                v_tp += 1
                status = "TP"
            else:
                v_fn += 1
                status = "FN"
        else:
            if any_fall_pred:
                v_fp += 1
                status = "FP"
            else:
                v_tn += 1
                status = "TN"

        vid_stats.append({
            "video_id": vid_id,
            "has_fall": vid_has_fall,
            "predicted_fall": any_fall_pred,
            "status": status,
            "num_clips": len(grp)
        })

    vid_df = pd.DataFrame(vid_stats)
    total_vids = len(vid_df)
    v_acc = (v_tp + v_tn) / total_vids
    v_prec = v_tp / (v_tp + v_fp) if (v_tp + v_fp) > 0 else 0
    v_rec = v_tp / (v_tp + v_fn) if (v_tp + v_fn) > 0 else 0
    v_spec = v_tn / (v_tn + v_fp) if (v_tn + v_fp) > 0 else 0
    v_f1 = 2 * (v_prec * v_rec) / (v_prec + v_rec) if (v_prec + v_rec) > 0 else 0

    print("\n======================================================")
    print("  Method B: Video-Level Evaluation (Paper Table 7)    ")
    print("======================================================")
    print(f"Videos: {total_vids} (Fall: {sum(vid_df.has_fall)}, Non-fall: {sum(~vid_df.has_fall)})")
    print(f"Confusion Matrix: TP={v_tp}, FP={v_fp}, TN={v_tn}, FN={v_fn}")
    print(f"Accuracy:    {v_acc*100:.2f}%")
    print(f"Recall:      {v_rec*100:.2f}%")
    print(f"Precision:   {v_prec*100:.2f}%")
    print(f"Specificity: {v_spec*100:.2f}%")
    print(f"F1-score:    {v_f1*100:.2f}%")
    print("======================================================\n")

if __name__ == "__main__":
    evaluate()
