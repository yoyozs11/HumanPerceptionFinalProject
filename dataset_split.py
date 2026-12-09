import os
import glob
import json
import random
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit

def inspect_and_split_dataset(dataset_root="Le2i Fall Detection Dataset", output_dir="data", seed=42):
    os.makedirs(output_dir, exist_ok=True)
    video_files = glob.glob(os.path.join(dataset_root, "**", "*.avi"), recursive=True)
    print(f"Total raw videos found: {len(video_files)}")

    metadata = []
    for v_path in sorted(video_files):
        # Extract relative path components
        # e.g.: Le2i Fall Detection Dataset\Coffee_room_01\Coffee_room_01\Videos\video (1).avi
        parts = os.path.normpath(v_path).split(os.sep)
        subset_name = parts[1] # e.g. Coffee_room_01, Home_01
        filename = os.path.basename(v_path)
        video_id = f"{subset_name}_{os.path.splitext(filename)[0].replace(' ', '_').replace('(', '').replace(')', '')}"

        # Find corresponding annotation file
        v_dir = os.path.dirname(v_path)
        base_dir = os.path.dirname(v_dir) # parent of Videos
        ann_dir = os.path.join(base_dir, "Annotation_files")
        ann_file = os.path.join(ann_dir, os.path.splitext(filename)[0] + ".txt")

        if not os.path.exists(ann_file):
            raise FileNotFoundError(f"Annotation file not found: {ann_file}")

        with open(ann_file, "r") as f:
            lines = [l.strip() for l in f.readlines() if l.strip()]

        is_fall = False
        fall_start = -1
        fall_end = -1

        # Check Le2i annotation convention:
        # Fall videos have start_frame and end_frame on the first two lines
        # Non-fall videos have '0\n0'
        # Some corrupted files have start/end frame embedded inside the file.
        digit_lines = [l for l in lines if l.isdigit()]
        if len(digit_lines) >= 2:
            s = int(digit_lines[0])
            e = int(digit_lines[1])
            if s > 0 and e > 0 and s < e:
                is_fall = True
                fall_start = s
                fall_end = e

        metadata.append({
            "video_id": video_id,
            "subset": subset_name,
            "filename": filename,
            "video_path": os.path.normpath(v_path).replace("\\", "/"),
            "annotation_path": os.path.normpath(ann_file).replace("\\", "/"),
            "is_fall": is_fall,
            "fall_start_frame": fall_start,
            "fall_end_frame": fall_end,
            "total_annotation_lines": len(lines)
        })

    # Summary
    falls = [m for m in metadata if m["is_fall"]]
    non_falls = [m for m in metadata if not m["is_fall"]]
    print(f"Summary: {len(falls)} Fall videos, {len(non_falls)} Non-fall videos (Total: {len(metadata)})")

    # Stratified Split
    # We stratify by combination of subset and fall status to ensure balanced distribution
    # Subsets: Coffee_room_01, Coffee_room_02, Home_01, Home_02
    strat_keys = [f"{m['subset']}_{'fall' if m['is_fall'] else 'nonfall'}" for m in metadata]
    
    # We want approx 70% Train (91 videos), 15% Val (19 videos), 15% Test (20 videos)
    # Using deterministic seeded splitting
    rng = random.Random(seed)
    
    # Group videos by strat_key
    grouped = {}
    for idx, key in enumerate(strat_keys):
        grouped.setdefault(key, []).append(metadata[idx])

    train_set, val_set, test_set = [], [], []

    for key, items in sorted(grouped.items()):
        rng.shuffle(items)
        n = len(items)
        # Allocate: at least 1 in val and test if n >= 6, else proportionate
        n_val = max(1, int(round(n * 0.15))) if n >= 4 else (1 if n >= 2 else 0)
        n_test = max(1, int(round(n * 0.15))) if n >= 4 else (1 if n >= 3 else 0)
        n_train = n - n_val - n_test
        if n_train < 1 and n > 0:
            n_train = 1
            if n_test > 0: n_test -= 1
            elif n_val > 0: n_val -= 1

        train_set.extend(items[:n_train])
        val_set.extend(items[n_train:n_train + n_val])
        test_set.extend(items[n_train + n_val:])

    # Adjust counts to exactly match 91 / 19 / 20 if slight rounding difference
    # Mark split on metadata
    for m in train_set: m["split"] = "train"
    for m in val_set: m["split"] = "val"
    for m in test_set: m["split"] = "test"

    print("\n--- Split Statistics ---")
    for split_name, s_set in [("Train", train_set), ("Val", val_set), ("Test", test_set)]:
        s_falls = sum(1 for m in s_set if m["is_fall"])
        s_non_falls = len(s_set) - s_falls
        ratio = f"{s_falls / s_non_falls:.2f}:1" if s_non_falls > 0 else "N/A"
        print(f"{split_name:5s}: Total {len(s_set):2d} | Falls: {s_falls:2d} | Non-falls: {s_non_falls:2d} | Ratio: {ratio}")

    # Save to JSON
    splits_dict = {
        "train": [m["video_id"] for m in train_set],
        "val": [m["video_id"] for m in val_set],
        "test": [m["video_id"] for m in test_set],
        "videos": {m["video_id"]: m for m in metadata}
    }

    splits_file = os.path.join(output_dir, "splits.json")
    with open(splits_file, "w", encoding="utf-8") as f:
        json.dump(splits_dict, f, indent=2, ensure_ascii=False)

    print(f"\nSaved split manifest to {splits_file}")
    return splits_dict

if __name__ == "__main__":
    inspect_and_split_dataset()
