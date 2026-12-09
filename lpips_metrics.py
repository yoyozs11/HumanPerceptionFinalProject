import cv2
import torch
import torch.nn.functional as F
import numpy as np
import lpips

def spectral_residual_saliency(rgb_frame: np.ndarray) -> np.ndarray:
    """
    Computes static visual saliency map using Spectral Residual (Hou & Zhang, CVPR 2007)
    on a single RGB uint8 frame (H, W, 3). Returns float32 map (H, W) normalized to sum=1.
    """
    gray = cv2.cvtColor(rgb_frame, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    # Resize slightly for spectral residual computation, then upsample smoothly
    h, w = gray.shape
    small = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA)

    fft = np.fft.fft2(small)
    log_amp = np.log(np.abs(fft) + 1e-8)
    phase = np.angle(fft)

    avg_log_amp = cv2.blur(log_amp, (3, 3))
    spectral_residual = log_amp - avg_log_amp

    saliency_small = np.abs(np.fft.ifft2(np.exp(spectral_residual + 1j * phase))) ** 2
    saliency_small = cv2.GaussianBlur(saliency_small.astype(np.float32), (9, 9), 2.5)
    saliency = cv2.resize(saliency_small, (w, h), interpolation=cv2.INTER_LINEAR)
    saliency = np.maximum(saliency, 0.0)
    total = saliency.sum()
    if total > 1e-12:
        saliency /= total
    else:
        saliency = np.ones((h, w), dtype=np.float32) / float(h * w)
    return saliency

class ThreeLPIPSCalculator:
    """
    Computes the three degradation measures proposed in Group 10 Proposal:
      1. Whole-frame LPIPS
      2. Person-region LPIPS (cropped using Le2i bounding boxes + margin, resized to fixed size)
      3. Saliency-weighted LPIPS (spatial LPIPS map weighted by Spectral Residual saliency of clean frame)
    """
    def __init__(self, net="alex", person_crop_size=128, bbox_margin=0.15, device=None):
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.person_crop_size = person_crop_size
        self.bbox_margin = bbox_margin
        # spatial=True outputs (B, 1, H, W) LPIPS map; its spatial mean equals spatial=False LPIPS!
        self.lpips_spatial = lpips.LPIPS(net=net, spatial=True).to(self.device).eval()
        for p in self.lpips_spatial.parameters():
            p.requires_grad = False

    @staticmethod
    def _to_lpips_tensor(frames_rgb_uint8: np.ndarray, device) -> torch.Tensor:
        # (T, H, W, 3) uint8 [0, 255] -> (T, 3, H, W) float [-1, 1]
        arr = (frames_rgb_uint8.astype(np.float32) / 127.5) - 1.0
        return torch.from_numpy(arr).permute(0, 3, 1, 2).to(device)

    @torch.no_grad()
    def compute_whole_only(self, clean_frames: np.ndarray, dist_frames: np.ndarray) -> float:
        t_clean = self._to_lpips_tensor(clean_frames, self.device)
        t_dist = self._to_lpips_tensor(dist_frames, self.device)
        s_map = self.lpips_spatial(t_clean, t_dist)
        return float(s_map.mean().item())

    @torch.no_grad()
    def compute_whole_and_saliency(self, clean_frames: np.ndarray, dist_frames: np.ndarray) -> tuple[float, float]:
        t_clean = self._to_lpips_tensor(clean_frames, self.device)
        t_dist = self._to_lpips_tensor(dist_frames, self.device)

        # (T, 1, H, W)
        s_map = self.lpips_spatial(t_clean, t_dist).squeeze(1)
        whole_lpips = float(s_map.mean().item())

        # Compute saliency weights from clean frames
        sal_weights = np.stack([spectral_residual_saliency(f) for f in clean_frames], axis=0)  # (T, H, W)
        w_t = torch.from_numpy(sal_weights).to(self.device)
        sal_lpips = float((s_map * w_t).sum(dim=(1, 2)).mean().item())

        return whole_lpips, sal_lpips

    @torch.no_grad()
    def compute_person_region(self, clean_frames: np.ndarray, dist_frames: np.ndarray, bboxes: np.ndarray) -> float:
        """
        bboxes: (T, 4) float array [x1, y1, x2, y2] in pixel coordinates of frames.
        Frames where x2 <= x1 or y2 <= y1 are skipped; falls back to whole-frame if none are valid.
        """
        T, H, W, _ = clean_frames.shape
        crops_c, crops_d = [], []
        sz = self.person_crop_size

        for t in range(T):
            x1, y1, x2, y2 = bboxes[t]
            if x2 <= x1 + 2 or y2 <= y1 + 2:
                continue
            bw = x2 - x1
            bh = y2 - y1
            mx = bw * self.bbox_margin
            my = bh * self.bbox_margin
            cx1 = max(0, int(np.floor(x1 - mx)))
            cy1 = max(0, int(np.floor(y1 - my)))
            cx2 = min(W, int(np.ceil(x2 + mx)))
            cy2 = min(H, int(np.ceil(y2 + my)))
            if cx2 <= cx1 + 2 or cy2 <= cy1 + 2:
                continue

            c_crop = cv2.resize(clean_frames[t, cy1:cy2, cx1:cx2], (sz, sz), interpolation=cv2.INTER_LINEAR)
            d_crop = cv2.resize(dist_frames[t, cy1:cy2, cx1:cx2], (sz, sz), interpolation=cv2.INTER_LINEAR)
            crops_c.append(c_crop)
            crops_d.append(d_crop)

        if len(crops_c) == 0:
            whole, _ = self.compute_whole_and_saliency(clean_frames, dist_frames)
            return whole

        tc = self._to_lpips_tensor(np.stack(crops_c, axis=0), self.device)
        td = self._to_lpips_tensor(np.stack(crops_d, axis=0), self.device)
        p_map = self.lpips_spatial(tc, td)
        return float(p_map.mean().item())

    @torch.no_grad()
    def compute_all(self, clean_frames: np.ndarray, dist_frames: np.ndarray, bboxes: np.ndarray = None) -> dict:
        whole, sal = self.compute_whole_and_saliency(clean_frames, dist_frames)
        person = self.compute_person_region(clean_frames, dist_frames, bboxes) if bboxes is not None else whole
        return {
            "whole_lpips": round(whole, 5),
            "person_lpips": round(person, 5),
            "saliency_lpips": round(sal, 5),
        }
