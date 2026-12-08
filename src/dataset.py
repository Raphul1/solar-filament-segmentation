import io
from pathlib import Path
from collections import defaultdict
from contextlib import redirect_stdout

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pycocotools.coco import COCO
from sklearn.model_selection import train_test_split


def split_coco_by_root_image(coco_obj, test_size=0.2, random_state=42):
    """Aynı fiziksel güneş görüntüsüne ait çoklu etiketleyici kayıtlarını
    veri sızıntısını önlemek için aynı split içinde tutar.
    """
    img_ids = coco_obj.getImgIds()
    img_infos = coco_obj.loadImgs(img_ids)

    id_to_root_name = {}
    for info in img_infos:
        file_name = info["file_name"]
        root_name = file_name.split("-")[-1] if "-" in file_name else file_name
        id_to_root_name[info["id"]] = root_name

    unique_roots = sorted(set(id_to_root_name.values()))
    train_roots, valid_roots = train_test_split(
        unique_roots, test_size=test_size, random_state=random_state
    )

    train_roots_set = set(train_roots)
    valid_roots_set = set(valid_roots)
    assert train_roots_set.isdisjoint(valid_roots_set)

    train_ids = [
        img_id for img_id, root in id_to_root_name.items() if root in train_roots_set
    ]
    valid_ids = [
        img_id for img_id, root in id_to_root_name.items() if root in valid_roots_set
    ]
    return train_ids, valid_ids


class SolarFilamentDataset(Dataset):
    """Tek etiketleyici kaydıyla çalışan temel segmentasyon veri seti."""

    def __init__(self, coco_file, img_dir, transform=None, target_size=1024, is_train=False):
        with redirect_stdout(io.StringIO()):
            self.coco = COCO(coco_file)

        self.img_dir = Path(img_dir)
        self.transform = transform
        self.target_size = target_size
        self.is_train = is_train
        self.img_ids = self.coco.getImgIds()

    def __len__(self):
        return len(self.img_ids)

    def _random_crop(self, image, mask):
        h, w = mask.shape[:2]
        max_y = h - self.target_size
        max_x = w - self.target_size
        if max_y < 0 or max_x < 0:
            return self._resize(image, mask)

        y = np.random.randint(0, max_y + 1)
        x = np.random.randint(0, max_x + 1)
        return (
            image[y:y + self.target_size, x:x + self.target_size].copy(),
            mask[y:y + self.target_size, x:x + self.target_size].copy(),
        )

    def _foreground_crop(self, image, mask):
        h, w = mask.shape[:2]
        if h < self.target_size or w < self.target_size:
            return self._resize(image, mask)

        fg_y, fg_x = np.where(mask > 0)
        if len(fg_y) == 0:
            return self._random_crop(image, mask)

        max_y = h - self.target_size
        max_x = w - self.target_size
        pixel_idx = np.random.randint(len(fg_y))
        target_y = int(fg_y[pixel_idx])
        target_x = int(fg_x[pixel_idx])

        y = np.random.randint(max(0, target_y - self.target_size + 1), min(max_y, target_y) + 1)
        x = np.random.randint(max(0, target_x - self.target_size + 1), min(max_x, target_x) + 1)
        return (
            image[y:y + self.target_size, x:x + self.target_size].copy(),
            mask[y:y + self.target_size, x:x + self.target_size].copy(),
        )

    def _resize(self, image, mask):
        image_resized = cv2.resize(
            image, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR
        )
        mask_resized = cv2.resize(
            mask, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST
        )
        return image_resized, mask_resized

    def __getitem__(self, idx):
        img_id = self.img_ids[idx]
        img_info = self.coco.loadImgs([img_id])[0]
        img_path = self.img_dir / img_info["file_name"]

        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Görüntü okunamadı: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)

        annotations = self.coco.loadAnns(self.coco.getAnnIds(imgIds=[img_id]))
        mask = np.zeros(image.shape[:2], dtype=np.uint8)
        for ann in annotations:
            instance_mask = self.coco.annToMask(ann)
            if instance_mask.shape != mask.shape:
                raise ValueError(f"{img_id}: Görüntü ve maske boyutları farklı.")
            mask = np.maximum(mask, instance_mask)

        h, w = mask.shape
        if not self.is_train or h < self.target_size or w < self.target_size:
            image, mask = self._resize(image, mask)
        else:
            p = np.random.rand()
            if p < 0.50:
                image, mask = self._resize(image, mask)
            elif p < 0.75:
                image, mask = self._random_crop(image, mask)
            else:
                image, mask = self._foreground_crop(image, mask)

        if self.transform is not None:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]

        mask = mask.to(torch.float32) if torch.is_tensor(mask) else mask.astype(np.float32)
        return image, mask


class MultiAnnotatorSolarDataset(Dataset):
    """Aynı görüntüye ait birden fazla etiketleyici maskesini ortalayarak
    kesirli [0, 1] soft-mask hedefleri üreten veri seti.
    """

    def __init__(self, coco_obj, img_ids, img_dir, transform=None, target_size=1024):
        self.coco = coco_obj
        self.img_dir = Path(img_dir)
        self.transform = transform
        self.target_size = target_size

        record_ids = list(img_ids)
        if not record_ids:
            raise ValueError("img_ids listesi boş.")
        if len(record_ids) != len(set(record_ids)):
            raise ValueError("img_ids içinde tekrarlanan kayıt kimlikleri var.")

        grouped = defaultdict(list)
        for img_id in record_ids:
            file_name = self.coco.loadImgs([img_id])[0]["file_name"]
            grouped[file_name].append(img_id)

        self.file_names = sorted(grouped.keys())
        self.grouped_ids = [grouped[file_name] for file_name in self.file_names]

    def __len__(self):
        return len(self.file_names)

    def _build_single_mask(self, img_id, shape):
        annotations = self.coco.loadAnns(self.coco.getAnnIds(imgIds=[img_id]))
        mask = np.zeros(shape, dtype=np.uint8)
        for ann in annotations:
            instance_mask = self.coco.annToMask(ann)
            if instance_mask.shape != mask.shape:
                raise ValueError(f"{img_id}: Görüntü ve maske boyutları farklı.")
            mask = np.maximum(mask, instance_mask)
        return (mask > 0).astype(np.uint8)

    def __getitem__(self, idx):
        file_name = self.file_names[idx]
        record_ids = self.grouped_ids[idx]
        img_path = self.img_dir / file_name

        image = cv2.imread(str(img_path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise FileNotFoundError(f"Görüntü okunamadı: {img_path}")

        image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        original_shape = image.shape[:2]

        image_resized = cv2.resize(
            image, (self.target_size, self.target_size), interpolation=cv2.INTER_LINEAR
        )

        resized_masks = []
        for img_id in record_ids:
            mask = self._build_single_mask(img_id, original_shape)
            mask_resized = cv2.resize(
                mask, (self.target_size, self.target_size), interpolation=cv2.INTER_NEAREST
            )
            resized_masks.append(mask_resized.astype(np.float32))

        soft_mask = np.stack(resized_masks, axis=0).mean(axis=0, dtype=np.float32)

        if self.transform is not None:
            augmented = self.transform(image=image_resized, mask=soft_mask)
            image_out, mask_out = augmented["image"], augmented["mask"]
        else:
            image_out, mask_out = image_resized, soft_mask

        mask_out = (
            mask_out.to(torch.float32)
            if torch.is_tensor(mask_out)
            else mask_out.astype(np.float32)
        )
        return image_out, mask_out