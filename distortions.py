import os
import tempfile
import subprocess
import cv2
import numpy as np

DISTORTION_NAMES = [
    "gaussian_blur",
    "motion_blur",
    "gaussian_noise",
    "low_light",
    "h264",
]

# Monotonic parameter search bounds for LPIPS calibration
PARAM_BOUNDS = {
    "gaussian_blur": (0.1, 15.0),    # sigma
    "motion_blur": (1.0, 45.0),      # kernel length
    "gaussian_noise": (0.5, 120.0),  # noise std in [0, 255]
    "low_light": (0.01, 0.99),       # degradation severity s in (0, 1)
    "h264": (0.0, 51.0),             # FFmpeg libx264 CRF
}

def _make_motion_kernel(length_int: int, angle_deg: float) -> np.ndarray:
    size = max(1, int(length_int))
    if size == 1:
        return np.ones((1, 1), dtype=np.float32)
    if size % 2 == 0:
        size += 1
    rad = np.deg2rad(angle_deg)
    dx, dy = np.cos(rad), np.sin(rad)
    kernel = np.zeros((size, size), dtype=np.float32)
    center = size // 2
    # Sample densely along the segment so no gaps occur
    steps = max(size * 4, 32)
    for t in np.linspace(-length_int / 2.0, length_int / 2.0, steps):
        x = int(round(center + t * dx))
        y = int(round(center + t * dy))
        if 0 <= x < size and 0 <= y < size:
            kernel[y, x] = 1.0
    s = kernel.sum()
    if s > 0:
        kernel /= s
    else:
        kernel[center, center] = 1.0
    return kernel

def apply_gaussian_blur(frames: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    """Pure spatial defocus blur parameterized by continuous Gaussian sigma."""
    if sigma <= 0.0:
        return frames.copy()
    out = np.empty_like(frames)
    for t in range(len(frames)):
        out[t] = cv2.GaussianBlur(frames[t], (0, 0), sigmaX=float(sigma), sigmaY=float(sigma))
    return out

def apply_motion_blur(frames: np.ndarray, length: float, seed: int = 42) -> np.ndarray:
    """Directional motion blur with smooth linear interpolation between integer kernel lengths."""
    if length <= 1.0:
        return frames.copy()
    rng = np.random.RandomState(seed)
    angle_deg = float(rng.uniform(0.0, 180.0))

    l_low = int(np.floor(length))
    l_high = int(np.ceil(length))
    alpha = float(length - l_low)

    k_low = _make_motion_kernel(l_low, angle_deg)
    k_high = _make_motion_kernel(l_high, angle_deg) if l_high != l_low else k_low

    out = np.empty_like(frames)
    for t in range(len(frames)):
        b_low = frames[t].astype(np.float32) if l_low <= 1 else cv2.filter2D(frames[t], -1, k_low).astype(np.float32)
        if alpha > 1e-6 and l_high != l_low:
            b_high = cv2.filter2D(frames[t], -1, k_high).astype(np.float32)
            blended = (1.0 - alpha) * b_low + alpha * b_high
        else:
            blended = b_low
        out[t] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return out

def apply_gaussian_noise(frames: np.ndarray, sigma: float, seed: int = 42) -> np.ndarray:
    """Additive per-frame zero-mean Gaussian noise in [0, 255] quantized to uint8."""
    if sigma <= 0.0:
        return frames.copy()
    rng = np.random.RandomState(seed)
    noise = rng.normal(0.0, float(sigma), size=frames.shape).astype(np.float32)
    noisy = frames.astype(np.float32) + noise
    return np.clip(np.round(noisy), 0, 255).astype(np.uint8)

def apply_low_light(frames: np.ndarray, severity: float, seed: int = 42) -> np.ndarray:
    """
    Physical low-light camera model:
    Reduced exposure + nonlinear gamma + Poisson shot noise + Gaussian read noise + 8-bit quantization.
    severity in (0.0, 1.0]: higher severity -> lower exposure, steeper gamma, stronger sensor noise.
    """
    s = float(np.clip(severity, 0.0, 0.999))
    if s <= 0.0:
        return frames.copy()
    rng = np.random.RandomState(seed)

    # Smooth physical low-light curve starting near identity as s -> 0:
    # Exposure drops from 1.0 -> ~0.04; gamma rises 1.0 -> 3.5; photon peak drops 4000 -> ~10.
    exposure = float(np.exp(-3.2 * s))
    gamma = 1.0 + 2.5 * s
    photon_peak = max(8.0, 4000.0 * float(np.exp(-6.0 * s)))
    read_sigma = 0.065 * (s ** 2.0)

    img_01 = frames.astype(np.float32) / 255.0
    signal = np.clip(exposure * (img_01 ** gamma), 0.0, 1.0)

    # Poisson shot noise + Gaussian read noise
    shot = rng.poisson(np.clip(signal * photon_peak, 0.0, None)).astype(np.float32) / photon_peak
    read = rng.normal(0.0, read_sigma, size=frames.shape).astype(np.float32)

    degraded = np.clip(shot + read, 0.0, 1.0)
    return np.round(degraded * 255.0).astype(np.uint8)

def apply_h264(frames: np.ndarray, crf: float, seed: int = 42, fps: float = 25.0) -> np.ndarray:
    """
    Real FFmpeg H.264 (libx264) compression including inter-frame prediction at given CRF.
    Input and output are RGB uint8 (T, H, W, 3).
    """
    T, H, W, C = frames.shape
    crf_int = int(np.clip(round(float(crf)), 0, 51))

    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp_path = tmp.name

    try:
        enc_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(fps),
            "-i", "-",
            "-c:v", "libx264", "-crf", str(crf_int),
            "-preset", "medium", "-pix_fmt", "yuv420p",
            tmp_path
        ]
        p_enc = subprocess.Popen(enc_cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        _, err_enc = p_enc.communicate(input=frames.astype(np.uint8).tobytes())
        if p_enc.returncode != 0:
            raise RuntimeError(f"FFmpeg H.264 encode error: {err_enc.decode('utf-8', errors='ignore')}")

        dec_cmd = [
            "ffmpeg", "-y", "-v", "error",
            "-i", tmp_path,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-"
        ]
        p_dec = subprocess.Popen(dec_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        raw_out, err_dec = p_dec.communicate()
        if p_dec.returncode != 0 or len(raw_out) == 0:
            raise RuntimeError(f"FFmpeg H.264 decode error: {err_dec.decode('utf-8', errors='ignore')}")

        dec_frames = np.frombuffer(raw_out, dtype=np.uint8).reshape((-1, H, W, 3))
        if len(dec_frames) < T:
            pad = np.repeat(dec_frames[-1:], T - len(dec_frames), axis=0)
            dec_frames = np.concatenate([dec_frames, pad], axis=0)
        elif len(dec_frames) > T:
            dec_frames = dec_frames[:T]
        return dec_frames.copy()
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)

def apply_distortion(frames: np.ndarray, dist_name: str, param: float, seed: int = 42) -> np.ndarray:
    if dist_name == "gaussian_blur":
        return apply_gaussian_blur(frames, param, seed=seed)
    elif dist_name == "motion_blur":
        return apply_motion_blur(frames, param, seed=seed)
    elif dist_name == "gaussian_noise":
        return apply_gaussian_noise(frames, param, seed=seed)
    elif dist_name == "low_light":
        return apply_low_light(frames, param, seed=seed)
    elif dist_name == "h264":
        return apply_h264(frames, param, seed=seed)
    else:
        raise ValueError(f"Unknown distortion: {dist_name}. Valid: {DISTORTION_NAMES}")
