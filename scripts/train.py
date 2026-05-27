"""
Train density classifier on TNMammo.

Modes
-----
single   — single EfficientNet on one view
multi    — shared-weight backbone, mean-pool late fusion (4 views)
attention — shared-weight backbone with learned per-view attention weights (4 views)
            Attention weights are saved per epoch for interpretability analysis.

Examples:
    python scripts/train.py --mode single --view left_cc
    python scripts/train.py --mode multi
    python scripts/train.py --mode attention

Checkpoints and metrics → experiments/<run_name>/
"""

import sys
import os
import argparse
import json

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import pandas as pd
from tqdm import tqdm

from src.dataset import TNMammoDataset, TNMammoMultiViewDataset, get_transforms
from src.model import build_single_view_model, MultiViewFusionModel, AttentionFusionModel
from src.utils import seed_everything, print_metrics

SPLIT_CSV = "tn-mammo-breast-density/TNMammo/TNMammo_labels_split.csv"
IMGS_DIR  = "tn-mammo-breast-density/TNMammo/images"


def collate_multiview(batch):
    views_list, labels, ids = zip(*batch)
    n_views = len(views_list[0])
    views = [torch.stack([v[i] for v in views_list]) for i in range(n_views)]
    return views, torch.tensor(labels), list(ids)


def run_epoch(model, loader, criterion, optimizer, device, train, mode):
    """
    mode: "single" | "multi" | "attention"
    Returns (loss, acc, y_true, y_pred).
    AttentionFusionModel returns (logits, attn) — we use only logits here.
    """
    model.train() if train else model.eval()
    total_loss, correct, n = 0.0, 0, 0
    all_true, all_pred = [], []

    grad_ctx = torch.enable_grad() if train else torch.no_grad()
    with grad_ctx:
        for batch in tqdm(loader, leave=False):
            if mode == "single":
                images, labels, _ = batch
                logits = model(images.to(device))
            else:
                views, labels, _ = batch
                inputs = [v.to(device) for v in views]
                out    = model(inputs)
                logits = out[0] if mode == "attention" else out

            labels = labels.to(device)
            loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * len(labels)
            correct    += (preds == labels).sum().item()
            n          += len(labels)
            all_true.extend(labels.cpu().tolist())
            all_pred.extend(preds.cpu().tolist())

    return total_loss / n, correct / n, all_true, all_pred


def main(args):
    seed_everything(42)

    if torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    print(f"Device: {device}")

    mode     = args.mode
    run_name = f"single_{args.view}" if mode == "single" else mode
    out_dir  = os.path.join("experiments", run_name)
    os.makedirs(out_dir, exist_ok=True)

    df       = pd.read_csv(SPLIT_CSV)
    train_df = df[df["split"] == "train"]
    val_df   = df[df["split"] == "val"]

    train_tf = get_transforms(train=True,  img_size=args.img_size)
    val_tf   = get_transforms(train=False, img_size=args.img_size)

    multiview = (mode != "single")
    if multiview:
        train_ds = TNMammoMultiViewDataset(train_df, IMGS_DIR, transform=train_tf)
        val_ds   = TNMammoMultiViewDataset(val_df,   IMGS_DIR, transform=val_tf)
        collate  = collate_multiview
    else:
        train_ds = TNMammoDataset(train_df, IMGS_DIR, view=args.view, transform=train_tf)
        val_ds   = TNMammoDataset(val_df,   IMGS_DIR, view=args.view, transform=val_tf)
        collate  = None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=4, collate_fn=collate)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch_size, shuffle=False,
                              num_workers=4, collate_fn=collate)

    if mode == "single":
        model = build_single_view_model(pretrained=True)
    elif mode == "multi":
        model = MultiViewFusionModel(pretrained=True)
    else:
        model = AttentionFusionModel(pretrained=True)
    model = model.to(device)

    # Class-balanced loss (A and D tend to be rarer than B/C)
    counts    = train_df["Labels"].value_counts().sort_index()
    weights   = torch.tensor(1.0 / counts.values, dtype=torch.float).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    best_val_acc = 0.0
    history      = []

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc, _, _ = run_epoch(
            model, train_loader, criterion, optimizer, device, True, mode)
        vl_loss, vl_acc, vl_true, vl_pred = run_epoch(
            model, val_loader,   criterion, optimizer, device, False, mode)
        scheduler.step()

        print(f"Epoch {epoch:3d} | train {tr_loss:.4f}/{tr_acc:.3f} | val {vl_loss:.4f}/{vl_acc:.3f}")
        history.append({"epoch": epoch,
                         "train_loss": tr_loss, "train_acc": tr_acc,
                         "val_loss":   vl_loss,  "val_acc":   vl_acc})

        if vl_acc > best_val_acc:
            best_val_acc = vl_acc
            torch.save(model.state_dict(), os.path.join(out_dir, "best.pt"))
            print(f"  -> saved best (val_acc={vl_acc:.3f})")

    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump(history, f, indent=2)

    # Final metrics on best checkpoint
    model.load_state_dict(torch.load(os.path.join(out_dir, "best.pt"), map_location=device))
    _, _, vl_true, vl_pred = run_epoch(
        model, val_loader, criterion, optimizer, device, False, mode)
    print("\n── Validation metrics (best checkpoint) ──")
    print_metrics(vl_true, vl_pred)
    print(f"\nCheckpoint: {out_dir}/best.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode",       choices=["single", "multi", "attention"], default="attention")
    parser.add_argument("--view",       default="left_cc",
                        help="single mode only: left_cc | left_mlo | right_cc | right_mlo")
    parser.add_argument("--epochs",     type=int,   default=30)
    parser.add_argument("--batch-size", type=int,   default=16)
    parser.add_argument("--lr",         type=float, default=1e-4)
    parser.add_argument("--img-size",   type=int,   default=224)
    args = parser.parse_args()
    main(args)
