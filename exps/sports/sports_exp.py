"""
sports_exp.py
=============
Single YOLOX Exp file for finetuning on MOT20 or SoccerNet-GSR.
All dataset-specific values are read from a YAML config file so
this file never needs to change between datasets.

Usage
-----
# SportsMOT
python tools/train.py \\
    -f exps/sports/sports_exp.py \\
    --config exps/sports/mot20_config.yaml \\
    -c weights/yolox_l.pth \\
    -d 1 -b 2 --fp16

# SoccerNet
python tools/train.py \\
    -f exps/sports/sports_exp.py \\
    --config exps/sports/soccernet_config.yaml \\
    -c weights/yolox_l.pth \\
    -d 1 -b 2 --fp16

Flags
-----
    -f        path to this Exp file
    -c        path to pretrained weights (yolox_l.pth)
    -d        number of GPUs
    -b        total batch size (must match batch_size in config)
    --fp16    mixed precision (recommended, saves VRAM)
    --config  path to YAML config
"""

import os
import torch
import yaml
import argparse
from yolox.exp import Exp as MyExp


# ---------------------------------------------------------------------------
# Config loader
# ---------------------------------------------------------------------------

def _load_config() -> dict:
    config_path = os.environ.get("YOLOX_CONFIG", None)
    
    if config_path is None:
        default = os.path.join(os.path.dirname(__file__), "soccernet_config.yaml")
        print(f"[sports_exp] No YOLOX_CONFIG env var set, using default: {default}")
        config_path = default

    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    print(f"[sports_exp] Loaded config : {config_path}")
    print(f"[sports_exp] Dataset       : {cfg.get('dataset')}")
    print(f"[sports_exp] num_classes   : {cfg.get('num_classes')}")
    print(f"[sports_exp] input_size    : {cfg.get('input_size')}")
    print(f"[sports_exp] max_epoch     : {cfg.get('max_epoch')}")
    print(f"[sports_exp] batch_size    : {cfg.get('batch_size')}")
    print(f"[sports_exp] lr_per_img    : {cfg.get('basic_lr_per_img')}")
    return cfg


# Load once at module level — YOLOX imports the Exp class, not __main__
CFG = _load_config()


# ---------------------------------------------------------------------------
# Exp class
# ---------------------------------------------------------------------------

class Exp(MyExp):
    def __init__(self):
        super().__init__()
        # ── dataset ──────────────────────────────────────────────────────────
        self.train_ann = CFG["train_ann"]
        self.val_ann   = CFG["val_ann"]
        self.test_ann  = CFG["test_ann"]
        self.data_dir  = CFG["data_dir"]
        # ── model ──────────────────────────────────────────────────────────
        self.num_classes = CFG["num_classes"]
        self.pretrained = CFG.get("pretrained", None)
        self.depth       = CFG["depth"]           # 1.0 = YOLOX-L
        self.width       = CFG["width"]           # 1.0 = YOLOX-L

        # ── input ──────────────────────────────────────────────────────────
        self.input_size  = tuple(CFG["input_size"])   # (H, W)
        self.test_size   = tuple(CFG["test_size"])
        self.random_size = CFG["random_size"]

        # ── training ───────────────────────────────────────────────────────
        self.max_epoch        = CFG["max_epoch"]
        self.warmup_epochs    = CFG["warmup_epochs"]
        self.no_aug_epochs    = CFG["no_aug_epochs"]
        self.basic_lr_per_img = CFG["basic_lr_per_img"]
        self.min_lr_ratio     = CFG["min_lr_ratio"]
        self.data_num_workers = CFG["data_num_workers"]  # FIX: was missing

        # ── augmentation ───────────────────────────────────────────────────
        self.mosaic_prob  = CFG["mosaic_prob"]
        self.mixup_prob   = CFG["mixup_prob"]
        self.hsv_prob     = CFG["hsv_prob"]
        self.flip_prob    = CFG["flip_prob"]
        self.degrees      = CFG["degrees"]
        self.translate    = CFG["translate"]
        self.mosaic_scale = CFG["mosaic_scale"]
        self.mixup_scale  = CFG["mixup_scale"]
        self.shear        = CFG["shear"]
        self.enable_mixup = CFG["enable_mixup"]

        # ── eval thresholds ────────────────────────────────────────────────
        self.test_conf = CFG["test_conf"]   # FIX: was missing
        self.nmsthre   = CFG["nmsthre"]     # FIX: was missing

        # ── eval interval ──────────────────────────────────────────────────
        self.eval_interval = CFG["eval_interval"]

        # ── experiment name (controls output folder) ───────────────────────
        self.exp_name = f"yolox_l_{CFG['dataset']}"

        # ─ output dir (overrides default) ─────────────────────────────────
        self.output_dir = os.path.join(
            "/mnt/data/Finetuned_Checkpoints_and_Config/yolox_l", 
            CFG.get('dataset', 'general')
        )
    # ------------------------------------------------------------------
    # Data loaders
    # ------------------------------------------------------------------

    def get_data_loader(self, batch_size: int, is_distributed: bool, no_aug: bool = False, cache_img: bool = False):
        from yolox.data import (
            DataLoader,
            InfiniteSampler,
            MosaicDetection,
            TrainTransform,
            worker_init_reset_seed,
        )
        from yolox.utils import wait_for_the_master
        from yolox.data.datasets.sports_datasets import MOT20Dataset, SoccerNetDataset

        with wait_for_the_master():
            if CFG["dataset"] == "sportsmot":
                dataset = MOT20Dataset(
                    data_dir = CFG["data_dir"],
                    ann_path = CFG["train_ann"],
                    img_size = self.input_size,
                    preproc  = TrainTransform(
                        max_labels = 500,
                        flip_prob  = self.flip_prob,
                        hsv_prob   = self.hsv_prob,
                    ),
                    cache    = cache_img,
                )
            elif CFG["dataset"] == "soccernet":
                dataset = SoccerNetDataset(
                    data_dir = CFG["data_dir"],
                    ann_path = CFG["train_ann"],
                    img_size = self.input_size,
                    preproc  = TrainTransform(
                        max_labels = 500,
                        flip_prob  = self.flip_prob,
                        hsv_prob   = self.hsv_prob,
                    ),
                    cache    = cache_img,
                )
            else:
                raise ValueError(
                    f"Unknown dataset '{CFG['dataset']}'. "
                    "Valid options: 'sportsmot', 'soccernet'"
                )

            # Wrap with MosaicDetection for Mosaic + MixUp augmentation.
            # max_labels=1000 because mosaic merges 4 images — more boxes expected.
            dataset = MosaicDetection(
                dataset      = dataset,
                mosaic       = not no_aug,
                img_size     = self.input_size,
                preproc      = TrainTransform(
                    max_labels = 1000,
                    flip_prob  = self.flip_prob,
                    hsv_prob   = self.hsv_prob,
                ),
                degrees      = self.degrees,
                translate    = self.translate,
                mosaic_scale = self.mosaic_scale,
                mixup_scale  = self.mixup_scale,
                shear        = self.shear,
                enable_mixup = self.enable_mixup,
                mosaic_prob  = self.mosaic_prob,
                mixup_prob   = self.mixup_prob,
            )

        sampler = InfiniteSampler(
            len(dataset), seed=self.seed if (hasattr(self, "seed") and self.seed is not None) else 0)

        batch_sampler = torch.utils.data.sampler.BatchSampler(
            sampler,
            batch_size = batch_size,
            drop_last  = False,
        )

        dataloader_kwargs = {
            "num_workers":    self.data_num_workers,
            "pin_memory":     True,
            "batch_sampler":  batch_sampler,
            "worker_init_fn": worker_init_reset_seed,
        }

        return DataLoader(dataset, **dataloader_kwargs)

    def get_eval_loader(self, batch_size: int, is_distributed: bool, **kwargs):
        import torch.utils.data  
        from yolox.data import DataLoader, ValTransform
        from yolox.data.datasets.sports_datasets import MOT20Dataset, SoccerNetDataset

        if CFG["dataset"] == "sportsmot":
            val_dataset = SportsMOTDataset(
                data_dir = CFG["data_dir"],
                ann_path = CFG["val_ann"],
                img_size = self.test_size,
                preproc  = ValTransform(legacy=False),
            )
        elif CFG["dataset"] == "soccernet":
            val_dataset = SoccerNetDataset(
                data_dir = CFG["data_dir"],
                ann_path = CFG["val_ann"],
                img_size = self.test_size,
                preproc  = ValTransform(legacy=False),
            )

        sampler = torch.utils.data.SequentialSampler(val_dataset)

        dataloader_kwargs = {
            "num_workers": self.data_num_workers,
            "pin_memory":  True,
            "sampler":     sampler,
            "batch_size":  batch_size,
        }

        return torch.utils.data.DataLoader(val_dataset, **dataloader_kwargs)

    def get_evaluator(self, batch_size: int, is_distributed: bool, test=False, legacy=False, **kwargs):
        from yolox.evaluators import COCOEvaluator

        val_loader = self.get_eval_loader(batch_size, is_distributed, **kwargs)

        return COCOEvaluator(
            dataloader  = val_loader,
            img_size    = self.test_size,
            confthre    = self.test_conf,
            nmsthre     = self.nmsthre,
            num_classes = self.num_classes,
            testdev     = False,
        )