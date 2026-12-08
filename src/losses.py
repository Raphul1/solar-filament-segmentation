import torch
import torch.nn as nn


class SoftBCEDiceLoss(nn.Module):
    """Kesirli [0, 1] soft-mask hedefler için AMP-uyumlu BCE + Dice kaybı."""

    def __init__(self, eps=1e-6):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.eps = eps

    def forward(self, logits, targets):
        if targets.ndim == 3:
            targets = targets.unsqueeze(1)

        if logits.shape != targets.shape:
            raise ValueError(f"Boyut uyuşmazlığı: {logits.shape} / {targets.shape}")

        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits_fp32 = logits.float()
            targets_fp32 = targets.to(device=logits.device, dtype=torch.float32)

            bce_loss = self.bce(logits_fp32, targets_fp32)

            probs = torch.sigmoid(logits_fp32)
            probs_flat = probs.flatten(start_dim=1)
            targets_flat = targets_fp32.flatten(start_dim=1)

            intersection = (probs_flat * targets_flat).sum(dim=1)
            sum_p = probs_flat.sum(dim=1)
            sum_y = targets_flat.sum(dim=1)

            dice_per_sample = 1.0 - (
                (2.0 * intersection + self.eps) / (sum_p + sum_y + self.eps)
            )

            non_empty = sum_y > 0
            if non_empty.any():
                dice_loss = dice_per_sample[non_empty].mean()
            else:
                dice_loss = logits_fp32.new_zeros(())

            return bce_loss + dice_loss