from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from pycocotools import mask as mask_util

from src.transforms import get_valid_transforms


def build_gt_dataframe(coco_obj, valid_ids):
    """Doğrulama kayıtlarından RLE kodlu Ground Truth DataFrame üretir."""
    gt_rows = []
    for img_id in valid_ids:
        annotations = coco_obj.loadAnns(coco_obj.getAnnIds(imgIds=[img_id]))
        for j, ann in enumerate(annotations):
            mask = coco_obj.annToMask(ann).astype(np.uint8)
            rle = mask_util.encode(np.asfortranarray(mask))
            gt_rows.append({
                "filament_id": f"{img_id}_{j}",
                "segmentation_rle": rle["counts"].decode("utf-8"),
            })
    return pd.DataFrame(gt_rows, columns=["filament_id", "segmentation_rle"])


def get_overlap_matrices(gt_layers, pred_layers):
    n_gt, height, width = gt_layers.shape
    n_pred = pred_layers.shape[0]

    gt_flat = gt_layers.reshape(n_gt, height * width)
    pred_flat = pred_layers.reshape(n_pred, height * width)

    intersection = torch.matmul(gt_flat, pred_flat.t())
    gt_areas = gt_flat.sum(dim=1).view(-1, 1)
    pred_areas = pred_flat.sum(dim=1).view(1, -1)
    union = gt_areas + pred_areas - intersection

    iou_matrix = torch.where(
        union == 0, torch.tensor(0.0, device=gt_layers.device), intersection / union
    )
    dice_matrix = torch.where(
        union == 0,
        torch.tensor(0.0, device=gt_layers.device),
        2 * intersection / (gt_areas + pred_areas),
    )
    return iou_matrix, dice_matrix


def fp_count_hit(hit_matrix):
    return (hit_matrix.sum(dim=0) == 0).sum().item()


def fn_count_hit(hit_matrix):
    return (hit_matrix.sum(dim=1) == 0).sum().item()


def rles_to_layers(rles, height=2048, width=2048):
    if not rles:
        return np.zeros((0, height, width), dtype=np.float32)
    rle_dicts = [{"size": [height, width], "counts": rle} for rle in rles]
    masks = mask_util.decode(rle_dicts)
    return masks.transpose(2, 0, 1).astype(np.float32)


def process_entry(annotator_image, gt_annotator_image_ids, pred_image_ids, gt_df, pred_df):
    image_id = annotator_image.split("-", maxsplit=1)[1]

    gt_rles = gt_df.loc[gt_annotator_image_ids == annotator_image, "segmentation_rle"].tolist()
    gt_layers = torch.from_numpy(rles_to_layers(gt_rles))

    pred_rles = pred_df.loc[pred_image_ids == image_id, "segmentation_rle"].tolist()
    pred_layers = torch.from_numpy(rles_to_layers(pred_rles))

    n_gt, n_pred = len(gt_rles), len(pred_rles)
    iou_matrix, dice_matrix = get_overlap_matrices(gt_layers, pred_layers)
    return iou_matrix, dice_matrix, n_gt, n_pred


def get_overlap_df(gt_df, pred_df):
    gt_annotator_image_ids = gt_df["filament_id"].str.split("_", n=1).str[0]
    pred_image_ids = pred_df["filament_id"].str.split("_", n=1).str[0]
    annotator_images = gt_annotator_image_ids.unique()

    overlap_df = pd.DataFrame({"annotator_image": annotator_images})
    results = overlap_df["annotator_image"].apply(
        process_entry,
        gt_annotator_image_ids=gt_annotator_image_ids,
        pred_image_ids=pred_image_ids,
        gt_df=gt_df,
        pred_df=pred_df,
    )
    (
        overlap_df["iou_matrix"],
        overlap_df["dice_matrix"],
        overlap_df["n_gt"],
        overlap_df["n_pred"],
    ) = zip(*results)
    return overlap_df


def get_pq_score(overlap_df, iou_threshold=0.5):
    tp_iou_scores = []
    fp_count = fn_count = 0

    for row in overlap_df.itertuples(index=False):
        iou_matrix, n_gt, n_pred = row.iou_matrix, row.n_gt, row.n_pred
        if n_gt == 0:
            fp_count += n_pred
            continue
        if n_pred == 0:
            fn_count += n_gt
            continue

        hit_matrix = iou_matrix > iou_threshold
        tp_iou_scores.extend(iou_matrix[hit_matrix].tolist())
        fp_count += fp_count_hit(hit_matrix)
        fn_count += fn_count_hit(hit_matrix)

    tp_count = len(tp_iou_scores)
    denominator = tp_count + 0.5 * fp_count + 0.5 * fn_count
    return sum(tp_iou_scores) / denominator if denominator > 0 else 0.0


def evaluate_cnn_pq(
    model,
    gt_df,
    val_image_paths,
    device,
    min_area=500,
    threshold=0.60,
    closing_size=5,
    target_size=1024,
):
    """Orijinal çözünürlükte örnek (instance) maskeleri çıkarıp Panoptic Quality hesaplar."""
    was_training = model.training
    model.eval()

    unique_val_paths = sorted({Path(path) for path in val_image_paths})
    val_transform = get_valid_transforms()
    kernel = (
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (closing_size, closing_size))
        if closing_size > 1
        else None
    )

    pred_records = []
    try:
        with torch.inference_mode():
            for img_path in unique_val_paths:
                image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
                if image is None:
                    raise FileNotFoundError(f"Görüntü okunamadı: {img_path}")

                orig_h, orig_w = image.shape
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
                image_resized = cv2.resize(
                    image, (target_size, target_size), interpolation=cv2.INTER_LINEAR
                )

                input_tensor = val_transform(image=image_resized)["image"].unsqueeze(0).to(device)
                logits = model(input_tensor)
                probs_small = torch.sigmoid(logits)[0, 0].float().cpu().numpy()

                probs_orig = cv2.resize(
                    probs_small, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR
                )
                binary_mask = (probs_orig > threshold).astype(np.uint8)

                if kernel is not None:
                    binary_mask = cv2.morphologyEx(binary_mask, cv2.MORPH_CLOSE, kernel)

                num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
                    binary_mask, connectivity=8
                )
                image_id = img_path.stem

                for label_id in range(1, num_labels):
                    if stats[label_id, cv2.CC_STAT_AREA] < min_area:
                        continue
                    instance_mask = (labels == label_id).astype(np.uint8)
                    rle = mask_util.encode(np.asfortranarray(instance_mask))
                    pred_records.append({
                        "filament_id": f"{image_id}_{label_id}",
                        "segmentation_rle": rle["counts"].decode("utf-8"),
                    })

        pred_df = pd.DataFrame(pred_records, columns=["filament_id", "segmentation_rle"])
        overlap_df = get_overlap_df(gt_df, pred_df)
        pq_score = float(get_pq_score(overlap_df))
        return pq_score, pred_df, overlap_df
    finally:
        model.train(was_training)