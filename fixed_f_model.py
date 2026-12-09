import os
import sys
import cv2
import torch
import torch.nn.functional as F
import numpy as np

sys.path.append(os.path.abspath("transformer-based-fall-detection"))
from uniformer import uniformer_small

class FixedFallDetectorF:
    """
    Fixed downstream Fall Detection Model (F).
    Supports .npz lossless RGB clips, video paths, RGB/BGR numpy arrays, or PyTorch tensors.
    """
    def __init__(self, checkpoint_path="models/fixed_f_model.pt", threshold=0.5, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.threshold = threshold
        self.mean = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 1, 1, 3)
        self.std = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 1, 1, 3)

        model = uniformer_small()
        model.embed_dim = 512
        model.reset_classifier(num_classes=2)

        assert os.path.exists(checkpoint_path), f"Checkpoint not found: {checkpoint_path}"
        ckpt = torch.load(checkpoint_path, map_location="cpu")
        state_dict = ckpt["model_state_dict"] if "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)

        model.eval()
        for p in model.parameters():
            p.requires_grad = False

        self.model = model.to(self.device)
        self.use_amp = (
            self.device.type == "cuda"
            and torch.cuda.is_available()
            and "GTX 16" not in torch.cuda.get_device_name(0)
        )
        print(f"FixedFallDetector (F) successfully initialized and frozen on {self.device} (AMP={self.use_amp}).")

    def preprocess_clip(self, clip_input, is_rgb=True) -> torch.Tensor:
        """
        Converts .npz path, video path, or (T, H, W, C) numpy array into (1, 3, 16, 224, 224) normalized tensor.
        By default assumes numpy array input is RGB (standard in lossless pipeline). Set is_rgb=False for BGR arrays.
        """
        if isinstance(clip_input, str):
            if clip_input.endswith(".npz"):
                frames = np.load(clip_input)["frames"].astype(np.float32)
            else:
                cap = cv2.VideoCapture(clip_input)
                frames = []
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                cap.release()
                frames = np.array(frames, dtype=np.float32)
        elif isinstance(clip_input, np.ndarray):
            frames = clip_input.astype(np.float32)
            if not is_rgb and frames.shape[-1] == 3:
                frames = frames[..., ::-1].copy()
        else:
            raise TypeError("Expected str path, np.ndarray frames, or torch.Tensor")

        T = len(frames)
        if T < 16:
            pad = np.repeat(frames[-1:], 16 - T, axis=0)
            frames = np.concatenate([frames, pad], axis=0)
        elif T > 16:
            frames = frames[:16]

        if frames.shape[1] != 224 or frames.shape[2] != 224:
            resized = [cv2.resize(f, (224, 224), interpolation=cv2.INTER_LINEAR) for f in frames]
            frames = np.array(resized, dtype=np.float32)

        frames = frames / 255.0
        frames = (frames - self.mean) / self.std
        tensor = torch.from_numpy(frames).permute(3, 0, 1, 2).unsqueeze(0).float()
        return tensor

    @torch.no_grad()
    def predict(self, clip_input, is_rgb=True) -> dict:
        if isinstance(clip_input, torch.Tensor):
            tensor = clip_input.to(self.device)
            if tensor.ndim == 4:
                tensor = tensor.unsqueeze(0)
        else:
            tensor = self.preprocess_clip(clip_input, is_rgb=is_rgb).to(self.device)

        with torch.amp.autocast("cuda", enabled=self.use_amp):
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1).squeeze(0)

        prob_fall = float(probs[1].item())
        prob_nonfall = float(probs[0].item())
        pred_label = 1 if prob_fall >= self.threshold else 0

        return {
            "pred_label": pred_label,
            "pred_name": "Fall" if pred_label == 1 else "Non-fall",
            "prob_fall": round(prob_fall, 4),
            "prob_nonfall": round(prob_nonfall, 4),
            "logits": [round(l.item(), 4) for l in logits.squeeze(0)]
        }
