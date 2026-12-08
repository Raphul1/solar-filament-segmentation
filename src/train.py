import argparse
import io
import time
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path

import pandas as pd
import segmentation_models_pytorch as smp
import torch
from pycocotools.coco import COCO
from torch.utils.data import DataLoader

from src.bn_surgery import freeze_bn_stats
from src.dataset import MultiAnnotatorSolarDataset, split_coco_by_root_image
from src.losses import SoftBCEDiceLoss
from src.metrics import build_gt_dataframe, evaluate_cnn_pq
from src.transforms import get_train_transforms


def parse_args():
    parser = argparse.ArgumentParser(description="MAGFiLO 1.0 Soft-Mask Segmentation Fine-Tuning")
    parser.add_argument("--img-dir", type=Path, required=True, help="Train images directory")
    parser.add_argument("--ann-path", type=Path, required=True, help="COCO annotation JSON path")
    parser.add_argument("--init-ckpt", type=Path, required=True, help="Initial model checkpoint")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--accum-steps", type=int, default=8)
    parser.add_argument("--target-size", type=int, default=1024)
    parser.add_argument("--freeze-bn", action="store_true", help="Freeze BatchNorm running stats")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)

    with redirect_stdout(io.StringIO()):
        coco = COCO(args.ann_path)

    train_ids, valid_ids = split_coco_by_root_image(coco)
    train_dataset = MultiAnnotatorSolarDataset(
        coco_obj=coco,
        img_ids=train_ids,
        img_dir=args.img_dir,
        transform=get_train_transforms(),
        target_size=args.target_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=1,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )

    gt_df = build_gt_dataframe(coco, valid_ids)
    unique_valid_files = sorted({coco.loadImgs([i])[0]["file_name"] for i in valid_ids})
    val_image_paths = [args.img_dir / fname for fname in unique_valid_files]

    model = smp.UnetPlusPlus(
        encoder_name="efficientnet-b4",
        encoder_weights=None,
        in_channels=3,
        classes=1,
    )
    model.load_state_dict(torch.load(args.init_ckpt, map_location="cpu"))
    model.to(device)

    criterion = SoftBCEDiceLoss(eps=1e-6).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=(device.type == "cuda"))

    run_dir = args.output_dir / f"soft_mask_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = run_dir / "best_cnn_softmask_1024.pth"

    baseline_pq, _, _ = evaluate_cnn_pq(
        model=model, gt_df=gt_df, val_image_paths=val_image_paths, device=device
    )
    best_val_pq = baseline_pq
    torch.save(model.state_dict(), best_ckpt_path)
    print(f"Baseline Validation PQ: {baseline_pq:.6f}")

    history = [{"epoch": 0, "train_loss": float("nan"), "val_pq": baseline_pq}]

    for epoch in range(1, args.epochs + 1):
        start_t = time.time()
        model.train()
        if args.freeze_bn:
            freeze_bn_stats(model)

        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        num_batches = len(train_loader)

        for batch_idx, (images, masks) in enumerate(train_loader):
            images = images.to(device, non_blocking=True)
            masks = masks.to(device, dtype=torch.float32, non_blocking=True).unsqueeze(1)

            group_start = (batch_idx // args.accum_steps) * args.accum_steps
            group_size = min(args.accum_steps, num_batches - group_start)

            with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                outputs = model(images)
                loss = criterion(outputs, masks)
                loss_scaled = loss / group_size

            scaler.scale(loss_scaled).backward()
            step = batch_idx + 1
            if step % args.accum_steps == 0 or step == num_batches:
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            running_loss += loss.detach().item()

        avg_loss = running_loss / num_batches
        val_pq, pred_df, _ = evaluate_cnn_pq(
            model=model, gt_df=gt_df, val_image_paths=val_image_paths, device=device
        )

        if val_pq > best_val_pq:
            best_val_pq = val_pq
            torch.save(model.state_dict(), best_ckpt_path)
            pred_df.to_csv(run_dir / "best_validation_predictions.csv", index=False)

        history.append({"epoch": epoch, "train_loss": avg_loss, "val_pq": val_pq})
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        print(
            f"Epoch {epoch}/{args.epochs} | Loss: {avg_loss:.4f} | "
            f"Val PQ: {val_pq:.6f} | Best PQ: {best_val_pq:.6f} | "
            f"Time: {(time.time() - start_t) / 60:.1f} min"
        )


if __name__ == "__main__":
    main()