# Failure Thresholds of Fall Detection Models under Different Video Distortion Conditions

100% reproducible, lossless-pipeline implementation evaluating a frozen fine-tuned **`UniFormer-small`** fall detector (`FixedFallDetectorF`) across **5 physical video distortions** under three full-testset (`287` clips / `18` videos) evaluations:
1. **Whole-Frame LPIPS** (`results_workstation/`)
2. **Three-Metric LPIPS Comparison** (`results_3metrics_workstation/`, Whole vs. Person vs. Saliency on the Whole-Frame calibrated conditions)
3. **Person-Region LPIPS Re-calibration** (`results_person_workstation/`)

---

## 1. Repository Structure

```text
FinalProject/
├── dataset_split.py                 # Video-level stratified split (seed=42) -> data/splits.json
├── clip_extractor.py                # Lossless FFmpeg RGB decode + bbox scaling -> .npz clips
├── le2i_clip_dataset.py             # PyTorch Dataset & WeightedRandomSampler
├── finetune_f.py                    # Fine-tune UniFormer-small (seed=42) -> models/fixed_f_model.pt
├── fixed_f_model.py                 # Frozen inference wrapper (eval(), no_grad, threshold=0.5)
├── evaluate_paper_metrics.py        # Clean baseline evaluation (clip-level & video-level)
├── distortions.py                   # 5 physical distortion generators + PARAM_BOUNDS
├── lpips_metrics.py                 # AlexNet LPIPS (Whole-Frame, Person-Region, Saliency-Weighted)
├── calibrate_lpips.py               # Train-only binary/CRF search for LPIPS calibration
├── evaluate_proposal.py             # Full evaluation, 2000x video bootstrap CI, thresholds, plots
├── make_report_figures.py           # Figures 1-3 of the written report
├── make_distortion_figure.py        # Clean vs. distorted example figures (also used by make_report_figures.py)
├── transformer-based-fall-detection/# UniFormer-small backbone definition
├── data/
│   ├── splits.json                  # Video-level Train/Val/Test split (94 / 18 / 18)
│   └── clean_clips_manifest.csv     # Clip metadata & 1-based frame indices (2,411 clips)
├── results/
│   ├── calibrated_params.json       # Whole-Frame LPIPS calibrated 5x5 parameters
│   └── calibrated_params_person.json# Person-Region LPIPS calibrated 5x5 parameters
├── results_workstation/             # Full 287-clip Whole-Frame evaluation outputs & plots
├── results_3metrics_workstation/    # Full 287-clip 3-LPIPS comparison & Spearman/bootstrap tests
├── results_person_workstation/      # Full 287-clip Person-Region re-calibrated evaluation & plots
├── requirements.txt
└── README.md
```

*(Note: `Le2i Fall Detection Dataset/`, `.venv/`, `data/clean_clips/*.npz`, and `models/*.pt` are excluded from Git via `.gitignore` due to size and dataset licensing, and can be regenerated with the exact commands below.)*

---

## 2. Environment Setup

- **Python**: `3.12`
- **System dependency**: `ffmpeg` & `ffprobe` on `PATH` (required for lossless raw AVI decoding and `libx264` H.264 compression)

```bash
# Option A: Conda (recommended on Linux workstation)
conda create -n final_proj python=3.12 -y
conda activate final_proj
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

# Option B: Python venv
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

---

## 3. Detailed Experimental Settings

### 3.1 Dataset & Video-Level Stratified Split (`dataset_split.py`)
- **Dataset**: Patched **Le2i Fall Detection Dataset** (`130` raw uncompressed `rawvideo` `.avi` videos across 4 subsets):
  - `Coffee_room_01` (`48` videos, `320×240`, `25 fps`)
  - `Coffee_room_02` (`22` videos, `320×240`, `25 fps`)
  - `Home_01` (`30` videos, `320×180` & `320×240`, `24 fps`)
  - `Home_02` (`30` videos, `320×180` & `320×240`, `24 fps`)
- **Strict Video-Level Isolation** (`seed=42`, stratified by `subset × is_fall`):
  - **Train**: `94` videos (`71` Fall / `23` Non-fall)
  - **Val**: `18` videos (`14` Fall / `4` Non-fall)
  - **Test**: `18` videos (`14` Fall / `4` Non-fall)
  - Zero video overlap (`train ∩ val = val ∩ test = train ∩ test = ∅`), and 100% of the `14` Test Fall videos produce `>= 1` Fall clip.

### 3.2 Lossless Clip Extraction & Boundary Buffer Rule (`clip_extractor.py`)
- **Zero Lossy `mp4v` Contamination**: Videos are decoded directly via `ffmpeg -an -vf scale=224:224 -f rawvideo -pix_fmt rgb24` into memory and saved as lossless `zlib`-compressed `.npz` archives (`frames`: `(16, 224, 224, 3)` `uint8` RGB; `bboxes`: `(16, 4)` `float32` dynamically scaled per video's original `orig_w × orig_h` to `224×224`).
- **Sliding Window & Labeling**:
  - `clip_len = 16`, `stride = 16`, `boundary_buffer_frames = 8`, `include_ambiguous = False`
  - **Fall (`1`)**: `intersection / fall_len >= 0.5` or `intersection / 16 >= 0.5`
  - **Non-fall (`0`)**: Non-fall video, or `intersection == 0` with `dist_to_fall >= 8` frames
  - **Ambiguous (`-1`)**: Excluded completely (`0` remaining in `clean_clips_manifest.csv`)
- **Total Extracted Clips**: `2,411` (`Train`: `113 Fall / 1,634 Non-fall`; `Val`: `25 Fall / 352 Non-fall`; `Test`: `21 Fall / 266 Non-fall`).

### 3.3 Downstream Fall Detector (`finetune_f.py` & `fixed_f_model.py`)
- **Architecture**: `UniFormer-small` initialized from Kinetics-400 (`Sense-X/uniformer_video`, `uniformer_small_k400_16x8.pth`), binary head (`Non-fall=0`, `Fall=1`).
- **Training Settings** (`seed=42`):
  - Frozen layers (`requires_grad=False`, kept `.eval()`): `patch_embed1.`, `patch_embed2.`, `blocks1.`, `blocks2.` (`20,259,266 / 21,196,226` trainable params)
  - Optimizer: `AdamW` (`lr_head=1e-4`, `lr_backbone=1e-5`, `weight_decay=1e-4`)
  - `WeightedRandomSampler`, `epochs=3`, `batch_size=2` with `grad_accum=2` (effective batch size `4`)
  - Checkpoint selection: highest `Val F1` (`Epoch 1`: `Val Acc=0.9894`, `Prec=0.8621`, `Rec=1.0000`, `F1=0.9259`)
- **Frozen Inference**: `model.eval()`, `requires_grad=False`, fixed threshold `0.5` (no threshold tuning on Test).
- **Clean Test Baseline (`evaluate_paper_metrics.py`)**:
  - Clip-level (`287` clips): `Accuracy=98.95%`, `Recall=100.00%`, `Precision=87.50%`, `Specificity=98.87%`, `F1=93.33%` (`TP=21, FP=3, TN=263, FN=0`)
  - Video-level (`18` videos): `Accuracy=94.44%`, `Recall=100.00%`, `Precision=93.33%`, `Specificity=75.00%`, `F1=96.55%` (`TP=14, FP=1, TN=3, FN=0`)

### 3.4 Five Physical Distortions (`distortions.py`)
All non-H.264 distortions operate strictly in memory on RGB `uint8` frames with zero JPEG/MP4 transcoding:
1. **`gaussian_blur`** (`sigma`, bounds `[0.1, 15.0]`): Pure isotropic spatial `cv2.GaussianBlur`. Applied to full continuous test videos before slicing clips.
2. **`motion_blur`** (`length`, bounds `[1.0, 45.0]`): Directional linear motion kernel (interpolated between floor/ceil integer lengths). Applied per 16-frame clip with deterministic `zlib.crc32(f"{clip_id}_L{level}")` angle in `[0°, 180°)`.
3. **`gaussian_noise`** (`sigma`, bounds `[0.5, 120.0]`): Independent per-frame zero-mean additive Gaussian noise clipped/quantized to `[0, 255]`. Applied to full continuous test videos (`video_id + level` seed) before slicing.
4. **`low_light`** (`severity s`, bounds `[0.01, 0.99]`): Physical camera chain combining exposure decay `exp(-3.2s)`, gamma `1 + 2.5s`, Poisson shot noise (`photon_peak = max(8, 4000·exp(-6s))`), Gaussian read noise (`read_sigma = 0.065·s^2`), and 8-bit quantization. Applied to full continuous test videos (`video_id + level` seed) before slicing.
5. **`h264`** (`CRF`, bounds `[0, 51]`): Real FFmpeg `libx264` (`-preset medium -pix_fmt yuv420p`) compressed continuously across each full video (preserving inter-frame P/B prediction without artificial 16-frame GOP resets) before slicing `[start_frame-1 : end_frame]`.

### 3.5 LPIPS Calibration (`calibrate_lpips.py` & `lpips_metrics.py`)
- **Backbone & Targets**: AlexNet LPIPS (`lpips.LPIPS(net="alex", spatial=True)`), RGB `[0, 255]` → `[-1, 1]`. Shared target levels **`[0.08, 0.16, 0.24, 0.32, 0.40]`** (bounded by H.264 max at `CRF=51`, which reaches only `0.40` whole-frame / `0.41` person-region on the calibration clips).
- **Calibration Set**: `30` stratified **Train** clips (`15 Fall + 15 Non-fall`, zero Val/Test leakage), tuned via 12-iteration monotonic binary search (continuous distortions) or exact integer CRF search over full-video H.264:

| Distortion | Target Metric | L1 (`0.08`) | L2 (`0.16`) | L3 (`0.24`) | L4 (`0.32`) | L5 (`0.40`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `gaussian_blur` (`sigma`) | **Whole-Frame** | `0.6584` | `0.8877` | `1.1651` | `1.4775` | `1.8753` |
| `gaussian_blur` (`sigma`) | **Person-Region** | `0.7239` | `1.0114` | `1.3273` | `1.7329` | `2.2236` |
| `motion_blur` (`length`) | **Whole-Frame** | `1.8325` | `3.6083` | `5.8770` | `9.5878` | `15.1252` |
| `motion_blur` (`length`) | **Person-Region** | `2.7134` | `4.8453` | `7.2912` | `11.1256` | `16.6211` |
| `gaussian_noise` (`sigma`) | **Whole-Frame** | `6.2620` | `9.5248` | `12.6130` | `15.7198` | `18.9658` |
| `gaussian_noise` (`sigma`) | **Person-Region** | `7.8375` | `11.5753` | `15.1621` | `18.8862` | `22.9964` |
| `low_light` (`severity`) | **Whole-Frame** | `0.1077` | `0.1761` | `0.2297` | `0.2751` | `0.3149` |
| `low_light` (`severity`) | **Person-Region** | `0.1099` | `0.1730` | `0.2251` | `0.2725` | `0.3167` |
| `h264` (`CRF`, full-video) | **Whole-Frame** | `34` | `40` | `45` | `48` | `51` |
| `h264` (`CRF`, full-video) | **Person-Region** | `29` | `36` | `41` | `46` | `50` |

- **Person-Region LPIPS Details**: Crops Le2i per-frame `bboxes` with `+15%` margin (`bbox_margin=0.15`), resizes each crop to `128×128`, and averages spatial LPIPS over all annotated frames in the clip.

### 3.6 Evaluation Protocol (`evaluate_proposal.py`)
- Evaluates Clean baseline + `25` calibrated conditions (`5 × 5`) on all `287` Test clips (`18` videos).
- **95% Confidence Intervals**: `2,000`-replicate **video-cluster bootstrap** (`resampling 18 test videos with replacement`).
- **Failure Threshold Rule**: First distortion level where `Recall < 90.0%` (since Clean Recall = `100.0%`).

---

## 4. One-Click Full Reproduction Pipeline

Place the patched `Le2i Fall Detection Dataset/` folder in the repository root and run:

```bash
# 1. Video-level stratified split (seed=42)
python dataset_split.py

# 2. Lossless RGB .npz clip & bbox extraction
python clip_extractor.py

# 3. Fine-tune UniFormer-small (seed=42)
python finetune_f.py --epochs 3

# 4. Clean baseline verification
python evaluate_paper_metrics.py

# 5. Calibrate 5 distortions on Train subset (Whole-Frame & Person-Region)
python calibrate_lpips.py --metric whole --num-fall 15 --num-nonfall 15
python calibrate_lpips.py --metric person --num-fall 15 --num-nonfall 15

# 6. Evaluate on full 287 Test clips (Whole-Frame, 3-LPIPS comparison, and Person-Region)
python evaluate_proposal.py --measure whole --output-dir results_workstation
python evaluate_proposal.py --measure all --output-dir results_3metrics_workstation
python evaluate_proposal.py --measure person --output-dir results_person_workstation

# 7. Figures 1-3 of the report (written to report/fig/)
python make_report_figures.py
```

---

## 5. Summary of Full Test-Set Results (`287` Clips / `18` Videos)

### 5.1 Failure Thresholds (`Recall < 90%`)

| Distortion | Whole-Frame Failure Threshold (`Recall < 90%`) | Person-Region Failure Threshold (`Recall < 90%`) | Key Behavior |
| :--- | :--- | :--- | :--- |
| **`h264`** | **L3** (`CRF=45`, `whole=0.259`, Rec **85.7%**) → L5 **71.4%** | **L3** (`CRF=41`, `person=0.206`, Rec **85.7%**) → L5 **76.2%** | Most damaging across both benchmarks |
| **`motion_blur`** | No failure up to L5 (L4 **90.5%**, L5 **95.2%**) | **L5** (`len=16.62`, `person=0.380`, Rec **85.7%**) | Crosses failure threshold under Person-Region alignment |
| **`gaussian_blur`** | No failure (Recall **100%**) | No failure (Recall **100%**) | Precision drops to **67.7%** (`FP=10`) at Person L5 |
| **`gaussian_noise`** | No failure (Recall **100%**) | No failure (Recall **100%**) | Moderate precision drop (**80.8%–84.0%**) |
| **`low_light`** | No failure (Recall **100%**) | No failure (Recall **100%**) | Highest robustness (`Prec 91.3%–100%`, `F1 > 95%`) |

### 5.2 Three-Metric Spearman Correlation (`results_3metrics_workstation/`, `N = 25` Conditions)

| LPIPS Measure | Spearman $\rho$ (vs. Recall) | $p$-value | Video-Cluster Bootstrap vs. `whole_lpips` |
| :--- | :---: | :---: | :--- |
| **`person_lpips`** | **`-0.5269`** | `6.81e-03` | `+0.0760`, 95% CI `[+0.0196, +0.0941]`, **$p = 0.014$** (and vs. saliency $p = 0.013$) |
| **`saliency_lpips`** | `-0.4889` | `1.31e-02` | `+0.0380`, 95% CI `[-0.0683, +0.0578]`, $p = 0.482$ |
| **`whole_lpips`** | `-0.4509` | `2.37e-02` | Baseline |
