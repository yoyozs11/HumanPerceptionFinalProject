import os
import cv2
import torch
import numpy as np
import pandas as pd
from torch.utils.data import Dataset, WeightedRandomSampler

class Le2iClipDataset(Dataset):
    """
    PyTorch Dataset for Le2i extracted lossless (.npz) or video clips.
    Loads 16-frame RGB clips and normalizes to tensor shape (C, T, H, W) for UniFormer.
    """
    def __init__(self, manifest_csv="data/clean_clips_manifest.csv", split="train", transform=None):
        df = pd.read_csv(manifest_csv)
        if split is not None:
            df = df[df["split"] == split].reset_index(drop=True)
        self.df = df
        self.transform = transform

        # Normalization constants (Kinetics / ImageNet standard)
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        clip_path = str(row["clip_path"]).replace("\\", "/")
        label = int(row["class_label"])

        if str(clip_path).endswith(".npz"):
            data = np.load(clip_path)
            frames = data["frames"].astype(np.float32) / 255.0  # Already RGB (T, H, W, C)
        else:
            cap = cv2.VideoCapture(clip_path)
            frames = []
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            cap.release()
            frames = np.array(frames, dtype=np.float32) / 255.0

        T = len(frames)
        if T < 16:
            pad = np.repeat(frames[-1:], 16 - T, axis=0)
            frames = np.concatenate([frames, pad], axis=0)
        elif T > 16:
            frames = frames[:16]

        frames = (frames - self.mean) / self.std
        tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).float()

        return {
            "video": tensor,
            "label": torch.tensor(label, dtype=torch.long),
            "clip_id": row["clip_id"],
            "video_id": row["video_id"],
            "split": row["split"]
        }

    def get_weighted_sampler(self):
        labels = self.df["class_label"].values
        class_counts = np.bincount(labels)
        class_weights = 1.0 / np.maximum(class_counts, 1)
        sample_weights = class_weights[labels]
        return WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True
        )
