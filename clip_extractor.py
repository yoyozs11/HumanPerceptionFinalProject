import os
import cv2
import json
import subprocess
import numpy as np
import pandas as pd
from tqdm import tqdm

def get_video_dimensions(v_path):
    """Returns (width, height) of the original video."""
    cap = cv2.VideoCapture(v_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    if w > 0 and h > 0:
        return w, h
    return 320, 240

def read_video_frames_rgb(v_path, target_size=(224, 224)):
    """
    Uses ffmpeg with -an and -vf scale to reliably decode RGB frames from Le2i AVI videos
    without any intermediate lossy re-encoding.
    """
    cmd = [
        'ffmpeg', '-v', 'error',
        '-i', v_path,
        '-an',
        '-vf', f'scale={target_size[0]}:{target_size[1]}',
        '-f', 'rawvideo',
        '-pix_fmt', 'rgb24', '-'
    ]
    pipe = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8)
    raw, _ = pipe.communicate()
    if pipe.returncode != 0 or len(raw) == 0:
        return None
    frames = np.frombuffer(raw, dtype=np.uint8).reshape((-1, target_size[1], target_size[0], 3))
    return frames

def parse_per_frame_bboxes(ann_path, orig_w, orig_h, target_w, target_h):
    """
    Parses Le2i annotation file for per-frame bounding boxes (1-based frame index).
    Returns dict: frame_num (int) -> [x1, y1, x2, y2] scaled to target size.
    """
    bboxes = {}
    if not os.path.exists(ann_path):
        return bboxes
    sx = target_w / float(orig_w)
    sy = target_h / float(orig_h)
    with open(ann_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or "," not in line:
                continue
            parts = line.split(",")
            if len(parts) == 6:
                try:
                    f_num = int(parts[0])
                    x1, y1, x2, y2 = float(parts[2]), float(parts[3]), float(parts[4]), float(parts[5])
                    if x2 > x1 and y2 > y1:
                        bboxes[f_num] = [
                            max(0.0, min(float(target_w), x1 * sx)),
                            max(0.0, min(float(target_h), y1 * sy)),
                            max(0.0, min(float(target_w), x2 * sx)),
                            max(0.0, min(float(target_h), y2 * sy)),
                        ]
                except ValueError:
                    continue
    return bboxes

def extract_clips(
    splits_file="data/splits.json",
    output_dir="data/clean_clips",
    manifest_csv="data/clean_clips_manifest.csv",
    clip_len=16,
    stride=16,
    target_size=(224, 224),
    boundary_buffer_frames=8,
    include_ambiguous=False
):
    """
    Extracts fixed-length 16-frame RGB clips losslessly (.npz) from raw Le2i videos.
    Stores both RGB uint8 frames (16, H, W, 3) and scaled per-frame bounding boxes (16, 4).
    """
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(manifest_csv), exist_ok=True)

    with open(splits_file, "r", encoding="utf-8") as f:
        splits_data = json.load(f)

    video_dict = splits_data["videos"]
    clips_records = []

    print(f"Extracting LOSSLESS RGB clips (.npz) (clip_len={clip_len}, stride={stride}, size={target_size})...")

    for video_id, v_info in tqdm(video_dict.items(), desc="Videos"):
        v_path = str(v_info["video_path"]).replace("\\", "/")
        ann_path = str(v_info.get("annotation_path", "")).replace("\\", "/")
        is_fall_video = v_info["is_fall"]
        fall_start = v_info["fall_start_frame"]
        fall_end = v_info["fall_end_frame"]
        split = v_info["split"]

        orig_w, orig_h = get_video_dimensions(v_path)
        frames = read_video_frames_rgb(v_path, target_size=target_size)
        if frames is None or len(frames) < clip_len:
            print(f"Warning: Could not read frames or video too short: {v_path}")
            continue

        bbox_map = parse_per_frame_bboxes(ann_path, orig_w, orig_h, target_size[0], target_size[1])
        fps = 25.0 if "Coffee" in v_info["subset"] else 24.0
        actual_frames = len(frames)

        clip_idx = 0
        for start_idx in range(0, actual_frames - clip_len + 1, stride):
            end_idx = start_idx + clip_len - 1
            f_start = start_idx + 1
            f_end = end_idx + 1
            start_time_sec = round(start_idx / fps, 3) if fps > 0 else 0.0
            end_time_sec = round((end_idx + 1) / fps, 3) if fps > 0 else 0.0

            if not is_fall_video:
                clip_label = 0
                label_name = "Non-fall"
            else:
                inter_start = max(f_start, fall_start)
                inter_end = min(f_end, fall_end)
                intersection = max(0, inter_end - inter_start + 1)
                fall_len = fall_end - fall_start + 1
                fall_overlap_ratio = intersection / fall_len if fall_len > 0 else 0.0
                clip_overlap_ratio = intersection / clip_len

                if fall_overlap_ratio >= 0.5 or clip_overlap_ratio >= 0.5:
                    clip_label = 1
                    label_name = "Fall"
                elif intersection == 0:
                    dist_to_fall = min(abs(f_start - fall_end), abs(fall_start - f_end))
                    if dist_to_fall >= boundary_buffer_frames:
                        clip_label = 0
                        label_name = "Non-fall"
                    else:
                        clip_label = -1
                        label_name = "Ambiguous"
                else:
                    clip_label = -1
                    label_name = "Ambiguous"

            if clip_label == -1 and not include_ambiguous:
                continue

            clip_id = f"{video_id}_c{clip_idx:03d}"
            clip_filename = f"{clip_id}.npz"
            clip_path = os.path.join(output_dir, clip_filename)

            clip_frames = frames[start_idx:start_idx + clip_len].copy()
            clip_bboxes = np.zeros((clip_len, 4), dtype=np.float32)
            valid_bbox_cnt = 0
            for k in range(clip_len):
                f_num = f_start + k
                if f_num in bbox_map:
                    clip_bboxes[k] = bbox_map[f_num]
                    valid_bbox_cnt += 1

            np.savez_compressed(clip_path, frames=clip_frames, bboxes=clip_bboxes)

            clips_records.append({
                "clip_id": clip_id,
                "video_id": video_id,
                "split": split,
                "clip_path": os.path.normpath(clip_path).replace("\\", "/"),
                "start_frame": f_start,
                "end_frame": f_end,
                "start_time": start_time_sec,
                "end_time": end_time_sec,
                "class_label": clip_label,
                "label_name": label_name,
                "valid_bbox_frames": valid_bbox_cnt,
                "width": target_size[0],
                "height": target_size[1],
                "fps": round(fps, 2)
            })
            clip_idx += 1

    df = pd.DataFrame(clips_records)
    df.to_csv(manifest_csv, index=False, encoding="utf-8")

    manifest_json = manifest_csv.replace(".csv", ".json")
    with open(manifest_json, "w", encoding="utf-8") as f:
        json.dump(clips_records, f, indent=2, ensure_ascii=False)

    print(f"\nExtracted total {len(clips_records)} lossless clips.")
    print("--- Clips Distribution by Split & Label ---")
    summary = df.groupby(["split", "label_name"]).size().unstack(fill_value=0)
    print(summary)
    print(f"\nManifest saved to:\n- {manifest_csv}\n- {manifest_json}")
    return df

if __name__ == "__main__":
    extract_clips()
