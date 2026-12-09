import os
import sys
import glob
import time
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import precision_recall_fscore_support, accuracy_score


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

# Add transformer-based-fall-detection to path
sys.path.append(os.path.abspath("transformer-based-fall-detection"))
from uniformer import uniformer_small
from huggingface_hub import hf_hub_download
from le2i_clip_dataset import Le2iClipDataset

def train_f_model(
    manifest_csv="data/clean_clips_manifest.csv",
    save_path="models/fixed_f_model.pt",
    epochs=5,
    batch_size=2,
    grad_accum=2,
    lr_head=1e-4,
    lr_backbone=1e-5,
    weight_decay=1e-4,
    seed=42,
    device="cuda" if torch.cuda.is_available() else "cpu"
):
    set_seed(seed)
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    print(f"=== Fine-tuning Downstream Fall Detection Model (F) ===")
    print(f"Device: {device} | Epochs: {epochs} | Batch size: {batch_size} (accum {grad_accum}, eff {batch_size * grad_accum})")

    # 1. Load Pretrained UniFormer
    print("Loading Kinetics-400 pretrained UniFormer-small...")
    model = uniformer_small()
    weights_path = hf_hub_download(repo_id="Sense-X/uniformer_video", filename="uniformer_small_k400_16x8.pth")
    state_dict = torch.load(weights_path, map_location="cpu")
    model.load_state_dict(state_dict)
    
    # Reset classifier for binary classification: 0 (Non-fall), 1 (Fall)
    model.embed_dim = 512
    model.reset_classifier(num_classes=2)
    model = model.to(device)

    # 2. Freeze stage 1 and stage 2 properly (uniformer_small names: patch_embed1/2, blocks1/2)
    frozen_prefixes = ("patch_embed1.", "patch_embed2.", "blocks1.", "blocks2.")
    for name, param in model.named_parameters():
        if name.startswith(frozen_prefixes):
            param.requires_grad = False

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable_params:,} / {total_params:,}", flush=True)

    # 3. Datasets and Loaders
    train_dataset = Le2iClipDataset(manifest_csv, split="train")
    val_dataset = Le2iClipDataset(manifest_csv, split="val")

    sampler = train_dataset.get_weighted_sampler()
    train_loader = DataLoader(train_dataset, batch_size=batch_size, sampler=sampler, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    print(f"Train samples: {len(train_dataset)} (Balanced Sampler) | Val samples: {len(val_dataset)}")

    # 4. Optimizer & Loss
    optimizer = torch.optim.AdamW([
        {"params": [p for n, p in model.named_parameters() if "head" in n and p.requires_grad], "lr": lr_head},
        {"params": [p for n, p in model.named_parameters() if "head" not in n and p.requires_grad], "lr": lr_backbone}
    ], weight_decay=weight_decay)

    criterion = nn.CrossEntropyLoss()
    use_amp = (
        device == "cuda"
        and torch.cuda.is_available()
        and "GTX 16" not in torch.cuda.get_device_name(0)
    )
    print(f"Mixed Precision (AMP): {use_amp}", flush=True)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = -1

    for epoch in range(1, epochs + 1):
        model.train()
        model.patch_embed1.eval()
        model.patch_embed2.eval()
        model.blocks1.eval()
        model.blocks2.eval()

        train_loss = 0.0
        start_time = time.time()
        optimizer.zero_grad()
        num_batches = len(train_loader)

        for step_idx, batch in enumerate(train_loader, start=1):
            videos = batch["video"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(videos)
                loss = criterion(outputs, labels)
                loss_scaled = loss / grad_accum

            scaler.scale(loss_scaled).backward()

            if step_idx % grad_accum == 0 or step_idx == num_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            train_loss += loss.item() * len(labels)
            if step_idx % 200 == 0:
                vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0
                print(f"  Epoch {epoch} step {step_idx}/{num_batches} ({time.time() - start_time:.1f}s, peak VRAM {vram_mb:.0f} MB)", flush=True)

        train_loss /= len(train_dataset)
        elapsed = time.time() - start_time

        # Validation phase
        model.eval()
        val_preds, val_targets = [], []
        val_loss = 0.0

        with torch.no_grad():
            for batch in val_loader:
                videos = batch["video"].to(device, non_blocking=True)
                labels = batch["label"].to(device, non_blocking=True)

                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(videos)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * len(labels)
                preds = torch.argmax(outputs, dim=1)
                val_preds.extend(preds.cpu().numpy())
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_dataset)
        acc = accuracy_score(val_targets, val_preds)
        prec, rec, f1, _ = precision_recall_fscore_support(val_targets, val_preds, average="binary", zero_division=0)

        print(f"Epoch [{epoch:2d}/{epochs:2d}] ({elapsed:.1f}s) | "
              f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
              f"Val Acc: {acc:.4f} | Prec: {prec:.4f} | Rec: {rec:.4f} | F1: {f1:.4f}", flush=True)

        # Save best model based on validation F1 score
        if f1 > best_val_f1 or (f1 == best_val_f1 and val_loss < best_val_loss):
            best_val_f1 = f1
            best_val_loss = val_loss
            best_epoch = epoch
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "val_f1": f1,
                "val_acc": acc,
                "val_loss": val_loss
            }, save_path)
            print(f"  --> Saved new best checkpoint to {save_path} (Val F1: {f1:.4f})", flush=True)

    print(f"\nFine-tuning completed. Best epoch: {best_epoch} with Val F1: {best_val_f1:.4f}")
    return save_path

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_f_model(epochs=args.epochs, batch_size=args.batch_size, grad_accum=args.grad_accum, seed=args.seed)
