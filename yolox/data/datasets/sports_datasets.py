"""
sports_datasets.py
==================
YOLOX Dataset classes for MOT20 and SoccerNet-GSR.

Both datasets use 2 classes:
    category_id 1 → class index 0 → "player"
    category_id 2 → class index 1 → "ball"

Place this file at:
    YOLOX/yolox/data/datasets/sports_datasets.py

Register in YOLOX/yolox/data/datasets/__init__.py:
    from .sports_datasets import MOT20Dataset, SoccerNetDataset

Directory layout expected
--------------------------
MOT20:
    /mnt/data/data/SportsMOT/MOT20/
        train/  test/
    /mnt/data/trak_out/mot20/
        instances_train.json
        instances_test.json

SoccerNet-GSR:
    /mnt/data/data/sn/SoccerNetGS/gamestate-2024/
        train/  test/  valid/
    /mnt/data/trak_out/sn/
        sn_train_coco.json
        sn_test_coco.json
        sn_valid_coco.json
"""

import os
import cv2
import numpy as np
from pycocotools.coco import COCO

from yolox.data.datasets.datasets_wrapper import Dataset


# ---------------------------------------------------------------------------
# Shared utility
# ---------------------------------------------------------------------------

def _remove_useless_info(coco: COCO) -> None:
    """Drop unused metadata fields to save RAM."""
    ds = coco.dataset
    ds.pop("info", None)
    ds.pop("licenses", None)
    for img in ds.get("images", []):
        img.pop("license", None)
        img.pop("coco_url", None)
        img.pop("date_captured", None)
        img.pop("flickr_url", None)
    for ann in ds.get("annotations", []):
        ann.pop("segmentation", None)


# ---------------------------------------------------------------------------
# Base dataset class — all shared logic lives here
# ---------------------------------------------------------------------------

class SportsDetectionDataset(Dataset):
    """
    Shared base for MOT20Dataset and SoccerNetDataset.

    Both datasets:
      - Are stored as COCO-format JSON (produced by universal_to_coco.py)
      - Use 2 classes: player (cat_id=1 → cls=0) and ball (cat_id=2 → cls=1)
      - Need the same three YOLOX-required methods:
            __getitem__   called by DataLoader each training step
            pull_item     called by MosaicDetection (raw, no preprocessing)
            load_anno     called by MixUp (annotations only, no image)

    Subclasses only need to define DEFAULT_* class variables and
    optionally override _get_img_path() if the path logic differs.
    """

    # Subclasses override these
    CLASSES       = ("player", "ball")
    DATASET_NAME  = "base"             # used in print messages only

    def __init__(
        self,
        data_dir:  str,
        ann_path:  str,
        img_size:  tuple = (864, 1536),
        preproc         = None,
        cache:     bool = False,
    ):
        """
        Args:
            data_dir  : root where image folders live
                        MOT20    → /mnt/data/data/SportsMOT/MOT20
                        SoccerNet→ /mnt/data/data/sn/SoccerNetGS/gamestate-2024
            ann_path  : full path to the COCO JSON annotation file
            img_size  : (height, width) fed to the model
            preproc   : TrainTransform or ValTransform from YOLOX
            cache     : load all images into RAM at init (faster, uses more RAM)
        """
        super().__init__(input_dimension=img_size, mosaic=True)

        self.data_dir = data_dir
        self.ann_path = ann_path
        self.img_size = img_size
        self.preproc  = preproc

        # --- load COCO annotations ---
        print(f"[{self.DATASET_NAME}] Loading annotations from {ann_path}")
        self.coco = COCO(ann_path)
        _remove_useless_info(self.coco)

        self.ids = self.coco.getImgIds()
        print(f"[{self.DATASET_NAME}] {len(self.ids)} images loaded.")

        # --- category_id (1-indexed in JSON) → class index (0-indexed in tensor) ---
        # cat_id 1 (player) → 0
        # cat_id 2 (ball)   → 1
        self.cat_ids       = sorted(self.coco.getCatIds())   # [1, 2]
        self.cat_id_to_cls = {
            cat_id: idx for idx, cat_id in enumerate(self.cat_ids)
        }
        self.class_ids = sorted(self.coco.getCatIds())   # [1] for MOT20, [1,2] for SoccerNet
        # --- optional RAM cache ---
        self._cache: dict[int, np.ndarray] = {}
        if cache:
            print(f"[{self.DATASET_NAME}] Caching {len(self.ids)} images into RAM ...")
            for img_id in self.ids:
                self._cache[img_id] = self._load_image(img_id)
            print(f"[{self.DATASET_NAME}] Cache complete.")

    # ------------------------------------------------------------------
    # YOLOX required interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self.ids)

    @Dataset.mosaic_getitem
    def __getitem__(self, index: int):
        """
        Called by the PyTorch DataLoader every training step.
        @resize_getitem handles resizing to self.input_dim automatically.

        Returns
        -------
        img      : np.ndarray [H, W, 3] BGR uint8
        target   : np.ndarray [N, 5]   float32  [x1, y1, x2, y2, class_index]
        img_info : tuple (height, width)
        img_id   : int
        """
            # handle mosaic enable/disable flag passed as tuple by MosaicDetection
        if not isinstance(index, int):
            if hasattr(index, 'item'):
                index = index.item()   # convert 0-dim tensor to int
            elif isinstance(index, (tuple, list)):
                self.enable_mosaic = index[0]
                index = index[1]

        img, target, img_info, img_id = self.pull_item(index)
        if self.preproc is not None:
            img, target = self.preproc(img, target, self.input_dim)
        return img, target, img_info, img_id

    def pull_item(self, index: int):
        """
        Raw item fetch — no preprocessing applied.
        Called by MosaicDetection to build mosaic tiles.
        Must return identical structure to __getitem__.

        Returns
        -------
        img      : np.ndarray [H, W, 3] BGR uint8
        target   : np.ndarray [N, 5]   float32  [x1, y1, x2, y2, class_index]
        img_info : tuple (height, width)
        img_id   : int
        """
        img_id = self.ids[index]
        img    = self._load_image(img_id)
        target = self.load_anno(index)
        h, w   = img.shape[:2]
        return img, target, (h, w), img_id

    def load_anno(self, index: int) -> np.ndarray:
        """
        Annotations only — no image loaded.
        Called by MixUp augmentation to merge two annotation arrays.

        Returns
        -------
        np.ndarray [N, 5] float32  columns: [x1, y1, x2, y2, class_index]
        Returns shape (0, 5) for frames with no annotations.

        Note: converts COCO [x, y, w, h] → [x1, y1, x2, y2] here.
        YOLOX loss and augmentation both expect x1y1x2y2 format.
        """
        img_id  = self.ids[index]
        ann_ids = self.coco.getAnnIds(imgIds=img_id)
        anns    = self.coco.loadAnns(ann_ids)

        boxes = []
        for ann in anns:
            if ann.get("iscrowd", 0):
                continue

            cls_index = self.cat_id_to_cls.get(ann["category_id"])
            if cls_index is None:
                continue

            x, y, w, h = ann["bbox"]        # COCO: top-left x,y + size
            if w <= 0 or h <= 0:
                continue

            # convert to x1y1x2y2
            boxes.append([x, y, x + w, y + h, float(cls_index)])

        if boxes:
            return np.array(boxes, dtype=np.float32)
        return np.zeros((0, 5), dtype=np.float32)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _load_image(self, img_id: int) -> np.ndarray:
        """Load one image by COCO image id. Checks RAM cache first."""
        if img_id in self._cache:
            return self._cache[img_id].copy()

        img_info = self.coco.loadImgs(img_id)[0]
        # file_name in JSON is relative to data_dir
        # e.g. "train/MOT20-01/img1/000001.jpg"
        img_path = os.path.join(self.data_dir, img_info["file_name"])

        img = cv2.imread(img_path)
        if img is None:
            raise FileNotFoundError(
                f"[{self.DATASET_NAME}] Image not found: {img_path}\n"
                f"Check that data_dir='{self.data_dir}' is correct and "
                f"the JSON file_name paths match your directory structure."
            )
        return img

    # convenience helpers for eval / visualisation
    def pull_image(self, index: int) -> np.ndarray:
        return self._load_image(self.ids[index])

    def pull_anno(self, index: int):
        return self.ids[index], self.load_anno(index)


# ---------------------------------------------------------------------------
# MOT20 dataset
# ---------------------------------------------------------------------------

class MOT20Dataset(SportsDetectionDataset):
    """
    YOLOX dataset class for MOT20 (converted to COCO format).

    Example usage in Exp file:
        from yolox.data.datasets import MOT20Dataset

        def get_data_loader(self, batch_size, is_distributed):
            dataset = MOT20Dataset(
                data_dir = "/mnt/data/data/SportsMOT/MOT20",
                ann_path = "/mnt/data/trak_out/mot20/instances_train.json",
                img_size = self.input_size,
                preproc  = TrainTransform(
                    max_labels=500,
                    flip_prob=self.flip_prob,
                    hsv_prob=self.hsv_prob,
                ),
            )
            ...
    """

    CLASSES = ("player",)
    DATASET_NAME = "MOT20"

    def __init__(
        self,
        data_dir: str = "/mnt/data/data/SportsMOT/MOT20",
        ann_path: str = "/mnt/data/trak_out/mot20/instances_train.json",
        img_size: tuple = (864, 1536),
        preproc        = None,
        cache:    bool = False,
    ):
        super().__init__(data_dir, ann_path, img_size, preproc, cache)


# ---------------------------------------------------------------------------
# SoccerNet-GSR dataset
# ---------------------------------------------------------------------------

class SoccerNetDataset(SportsDetectionDataset):
    """
    YOLOX dataset class for SoccerNet-GSR (converted to COCO format).

    Example usage in Exp file:
        from yolox.data.datasets import SoccerNetDataset

        def get_data_loader(self, batch_size, is_distributed):
            dataset = SoccerNetDataset(
                data_dir = "/mnt/data/data/sn/SoccerNetGS/gamestate-2024",
                ann_path = "/mnt/data/trak_out/sn/sn_train_coco.json",
                img_size = self.input_size,
                preproc  = TrainTransform(
                    max_labels=500,
                    flip_prob=self.flip_prob,
                    hsv_prob=self.hsv_prob,
                ),
            )
            ...
    """

    CLASSES      = ("player", "ball")
    DATASET_NAME = "SoccerNet"

    def __init__(
        self,
        data_dir: str = "/mnt/data/data/sn/SoccerNetGS/gamestate-2024",
        ann_path: str = "/mnt/data/trak_out/sn/sn_train_coco.json",
        img_size: tuple = (864, 1536),
        preproc        = None,
        cache:    bool = False,
    ):
        super().__init__(data_dir, ann_path, img_size, preproc, cache)