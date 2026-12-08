import argparse
from pathlib import Path

import torch
import torch.nn as nn

BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


def freeze_bn_stats(model):
    """İnce ayar sırasında running_mean ve running_var istatistiklerini sabit tutar."""
    count = 0
    for module in model.modules():
        if isinstance(module, BN_TYPES):
            if (
                not module.track_running_stats
                or module.running_mean is None
                or module.running_var is None
            ):
                raise RuntimeError("Kayıtlı istatistiği olmayan BN katmanı bulundu.")
            module.eval()
            count += 1
    return count


def restore_bn_running_stats(target_ckpt_path, source_ckpt_path, output_ckpt_path):
    """İnce ayarlı ağırlıkları koruyup BatchNorm istatistiklerini referans modelden aktarır."""
    target_state = torch.load(target_ckpt_path, map_location="cpu")
    source_state = torch.load(source_ckpt_path, map_location="cpu")

    stat_keys = [
        k for k in target_state if k.endswith(".running_mean") or k.endswith(".running_var")
    ]
    if not stat_keys:
        raise RuntimeError("BatchNorm istatistikleri bulunamadı.")

    for key in stat_keys:
        if key not in source_state:
            raise KeyError(f"Referans checkpoint içinde eksik anahtar: {key}")
        if target_state[key].shape != source_state[key].shape:
            raise ValueError(f"Boyut uyuşmazlığı: {key}")
        target_state[key] = source_state[key].clone()

    Path(output_ckpt_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(target_state, output_ckpt_path)
    print(f"Aktarılan BN istatistik sayısı: {len(stat_keys)} -> {output_ckpt_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BatchNorm running statistics surgery")
    parser.add_argument("--soft-ckpt", required=True, help="Soft-mask fine-tuned checkpoint")
    parser.add_argument("--base-ckpt", required=True, help="Baseline checkpoint")
    parser.add_argument("--out-ckpt", required=True, help="Output hybrid checkpoint path")
    args = parser.parse_args()

    restore_bn_running_stats(args.soft_ckpt, args.base_ckpt, args.out_ckpt)