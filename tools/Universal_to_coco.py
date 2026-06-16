# # /// script
# # requires-python = ">=3.12"
# # dependencies = [
# #     "opencv-python",
# #     "tqdm"
# # ]
# # ///

# import os
# import json
# import cv2
# from tqdm import tqdm


# class UniversalToCOCO:
#     """
#     Converts MOT-challenge-format datasets (SportsMOT, MOT17, MOT20)
#     and SoccerNet-GSR datasets to COCO detection format for YOLOX.

#     Category IDs (1-indexed, as required by COCO / YOLOX):
#         1 -> player  (GSR: player + goalkeeper + referee all map here)
#         2 -> ball    (GSR: category_id == 4)

#     Usage:
#         # SportsMOT
#         converter = UniversalToCOCO("/path/to/SportsMOT", "instances_train.json")
#         converter.convert_mot_format("train")
#         converter.save()

#         # SoccerNet-GSR
#         converter = UniversalToCOCO("/path/to/SoccerNetGS/gamestate-2024", "sn_train_coco.json")
#         converter.convert_soccernet_gsr("train")
#         converter.save()
#     """

#     # FIX #4: category IDs are 1-indexed to comply with COCO/YOLOX convention.
#     CATEGORIES = [
#         {"id": 1, "name": "player"},
#         {"id": 2, "name": "ball"},
#     ]

#     def __init__(self, data_root: str, output_name: str):
#         self.data_root = data_root
#         self.coco = {
#             "images": [],
#             "annotations": [],
#             "categories": self.CATEGORIES,
#         }
#         self.output_path = os.path.join(data_root, output_name)
#         self.img_id = 0
#         self.ann_id = 0

#     # ------------------------------------------------------------------
#     # Core helpers
#     # ------------------------------------------------------------------

#     def add_image(self, relative_path: str, height: int, width: int) -> int:
#         """Register one image and return its assigned COCO image id."""
#         self.img_id += 1
#         self.coco["images"].append({
#             "id": self.img_id,
#             "file_name": relative_path,
#             "height": height,
#             "width": width,
#         })
#         return self.img_id

#     def add_ann(self, image_id: int, bbox: list, category_id: int = 1):
#         """
#         Register one bounding box annotation.

#         Args:
#             image_id:    COCO image id (returned by add_image).
#             bbox:        [x, y, w, h] in pixels, top-left origin.
#             category_id: 1=player, 2=ball  (1-indexed).
#         """
#         self.ann_id += 1
#         self.coco["annotations"].append({
#             "id": self.ann_id,
#             "image_id": image_id,
#             "category_id": category_id,
#             "bbox": bbox,
#             "area": bbox[2] * bbox[3],
#             "iscrowd": 0,
#         })

#     def save(self):
#         os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
#         with open(self.output_path, "w") as f:
#             json.dump(self.coco, f)
#         print(f"Saved {len(self.coco['images'])} images, "
#               f"{len(self.coco['annotations'])} annotations → {self.output_path}")

#     # ------------------------------------------------------------------
#     # SportsMOT / MOT17 / MOT20
#     # ------------------------------------------------------------------

#     def convert_mot_format(self, split: str):
#         """
#         Converts a MOT-challenge-format dataset split to COCO.

#         Expected structure:
#             <data_root>/
#                 <split>/
#                     <SEQ_NAME>/
#                         img1/
#                             000001.jpg
#                             ...
#                         gt/
#                             gt.txt       (absent for test splits)
#                         seqinfo.ini

#         gt.txt columns (1-indexed):
#             frame_id, track_id, x, y, w, h, conf, class_id, visibility

#         Rows with conf==0 are ignore/distractor regions and are skipped.
#         Only class_id==1 (pedestrian/player) rows are kept.
#         """
#         split_path = os.path.join(self.data_root, split)
#         sequences = sorted([
#             d for d in os.listdir(split_path)
#             if os.path.isdir(os.path.join(split_path, d))
#         ])

#         for seq in tqdm(sequences, desc=f"MOT {split}"):
#             seq_path = os.path.join(split_path, seq)
#             img_dir = os.path.join(seq_path, "img1")
#             gt_file = os.path.join(seq_path, "gt", "gt.txt")

#             # --- image dimensions from first frame ---
#             first_img_path = os.path.join(img_dir, "000001.jpg")
#             sample = cv2.imread(first_img_path)
#             if sample is None:
#                 print(f"  Warning: cannot read {first_img_path}, skipping {seq}")
#                 continue
#             h, w = sample.shape[:2]

#             # FIX #2: use add_image() consistently instead of duplicating logic.
#             # Build frame_number -> coco_image_id map.
#             frame_map: dict[int, int] = {}
#             for img_name in sorted(os.listdir(img_dir)):
#                 if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
#                     continue
#                 rel_p = os.path.join(split, seq, "img1", img_name)
#                 coco_id = self.add_image(rel_p, h, w)
#                 frame_num = int(os.path.splitext(img_name)[0])
#                 frame_map[frame_num] = coco_id

#             # FIX #5: guard on file existence instead of split name so val/test
#             # images are still registered even when gt.txt is absent.
#             if not os.path.exists(gt_file):
#                 continue

#             with open(gt_file, "r") as f:
#                 for line in f:
#                     line = line.strip()
#                     if not line:
#                         continue
#                     p = line.split(",")

#                     # FIX #6: skip ignore/distractor rows (conf == 0).
#                     conf = int(float(p[6]))
#                     if conf == 0:
#                         continue

#                     # Only keep pedestrian/player class (class_id == 1).
#                     class_id = int(p[7])
#                     if class_id != 1:
#                         continue

#                     frame_num = int(p[0])
#                     coco_img_id = frame_map.get(frame_num)
#                     if coco_img_id is None:
#                         continue

#                     bbox = [float(p[2]), float(p[3]), float(p[4]), float(p[5])]
#                     # FIX #4: use 1-indexed category id.
#                     self.add_ann(coco_img_id, bbox, category_id=1)

#     # ------------------------------------------------------------------
#     # SoccerNet-GSR
#     # ------------------------------------------------------------------

#     def convert_soccernet_gsr(self, split: str):
#         """
#         Converts SoccerNet GameState Reconstruction (GSR) v1.3 to COCO.

#         Expected structure:
#             <data_root>/
#                 sequences_info.json     <- lives at data_root level
#                 <split>/
#                     <SEQ_NAME>/
#                         img1/
#                         Labels-GameState.json

#         GSR category_id mapping → unified COCO category_id:
#             1 (player)     -> 1
#             2 (goalkeeper) -> 1
#             3 (referee)    -> 1
#             4 (ball)       -> 2   (kept but can be excluded by commenting out)

#         FIX #7: sequences_info.json is expected at data_root, NOT inside
#         the split sub-folder. Pass the parent directory as data_root.
#         """
#         # FIX #7: sequences_info.json sits at data_root, not inside split/.
#         info_file = os.path.join(self.data_root, split, "sequences_info.json")
#         if not os.path.exists(info_file):
#             raise FileNotFoundError(        
#                 f"sequences_info.json not found at {info_file}.\n"
#                 "Make sure data_root points to the gamestate-2024/ directory, "
#                 "not to a split sub-folder."
#             )

#         with open(info_file, "r") as f:
#             all_info = json.load(f)

#         # GSR uses "validation" internally; callers may pass "valid".
#         key = "validation" if split in ("valid", "val") else split
#         sequences = all_info.get(key, [])
#         if not sequences:
#             print(f"  Warning: no sequences found for split '{key}' in sequences_info.json")

#         for seq in tqdm(sequences, desc=f"SoccerNet-GSR {split}"):
#             seq_name = seq["name"]
#             # FIX #7: frames live under data_root/<split>/<seq_name>/
#             seq_dir = os.path.join(self.data_root, split, seq_name)
#             label_file = os.path.join(seq_dir, "Labels-GameState.json")

#             if not os.path.exists(label_file):
#                 print(f"  Warning: label file missing for {seq_name}, skipping.")
#                 continue

#             with open(label_file, "r") as f:
#                 data = json.load(f)

#             # 1. Register images and build SoccerNet image_id -> COCO image_id map.
#             sn_id_to_coco_id: dict[str, int] = {}
#             for img_info in data.get("images", []):
#                 rel_p = os.path.join(split, seq_name, "img1", img_info["file_name"])
#                 coco_id = self.add_image(rel_p, img_info["height"], img_info["width"])
#                 # Cast to str: GSR annotation image_ids are sometimes ints in JSON
#                 # but we normalise both sides to string for reliable lookup.
#                 sn_id_to_coco_id[str(img_info["image_id"])] = coco_id

#             # 2. Register annotations.
#             for ann in data.get("annotations", []):
#                 cat_id = ann.get("category_id")

#                 # FIX #4: map to 1-indexed unified categories.
#                 # player(1) + goalkeeper(2) + referee(3) -> 1 (player)
#                 # ball(4) -> 2 (ball)
#                 if cat_id in (1, 2, 3):
#                     unified_cat = 1
#                 elif cat_id == 4:
#                     unified_cat = 2
#                 else:
#                     continue  # unknown category, skip

#                 coco_img_id = sn_id_to_coco_id.get(str(ann.get("image_id")))
#                 if coco_img_id is None:
#                     continue

#                 # GSR stores pixel-space bbox as a dict: {x, y, w, h}
#                 box = ann.get("bbox_image")
#                 if not box:
#                     continue

#                 # Basic sanity filter: skip degenerate boxes (w or h < 5px).
#                 if box["w"] < 5 or box["h"] < 5:
#                     continue

#                 self.add_ann(
#                     coco_img_id,
#                     [box["x"], box["y"], box["w"], box["h"]],
#                     unified_cat,
#                 )

#     # FIX #3: first param renamed from 'converter' to 'self'.
#     def convert_yolo_format(self, split: str):
#         """
#         Stub for YOLO-format datasets (normalised [cls, cx, cy, w, h] per image).
#         Requires reading image dimensions for every frame to de-normalise.
#         Not needed for SportsMOT or SoccerNet-GSR.
#         """
#         raise NotImplementedError("YOLO format conversion not yet implemented.")


# # =============================================================================
# # Entry points
# # =============================================================================

# if __name__ == "__main__":

#     # # --- SportsMOT ---
#     # SPORTSMOT_ROOT = "/mnt/data/data/SportsMOT/MOT20"
#     # SPORTSMOT_OUT  = "/mnt/data/trak_out/mot20"
#     # for split in ["train", "test"]:
#     #     converter = UniversalToCOCO(SPORTSMOT_ROOT, f"instances_{split}.json")
#     #     converter.output_path = os.path.join(SPORTSMOT_OUT, f"instances_{split}.json")
#     #     converter.convert_mot_format(split)
#     #     converter.save()

#     # --- SoccerNet-GSR ---
#     # data_root must be the gamestate-2024/ directory (where sequences_info.json lives).
#     SN_ROOT = "/mnt/data/data/sn/SoccerNetGS/gamestate-2024"
#     SN_OUT  = "/mnt/data/trak_out/sn"

#     for split in ["train", "test", "valid"]:
#         converter = UniversalToCOCO(SN_ROOT, f"sn_{split}_coco.json")
#         converter.output_path = os.path.join(SN_OUT, f"sn_{split}_coco.json")
#         converter.convert_soccernet_gsr(split)
#         converter.save()    

































# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "opencv-python",
#     "tqdm"
# ]
# ///

import os
import json
import cv2
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Shared category definitions — pass the right one to UniversalToCOCO
# ---------------------------------------------------------------------------

# MOT20: pedestrian/player only — no ball annotations exist
MOT_CATEGORIES = [
    {"id": 1, "name": "player"},
]

# SoccerNet-GSR: player + ball
SN_CATEGORIES = [
    {"id": 1, "name": "player"},
    {"id": 2, "name": "ball"},
]


class UniversalToCOCO:
    """
    Converts MOT-challenge-format datasets (MOT17, MOT20, SportsMOT)
    and SoccerNet-GSR datasets to COCO detection format for YOLOX.

    Category IDs (1-indexed, required by COCO / YOLOX):
        MOT20:      1 → player
        SoccerNet:  1 → player,  2 → ball

    Usage
    -----
        # MOT20 — 1 class
        converter = UniversalToCOCO(
            data_root  = "/mnt/data/data/SportsMOT/MOT20",
            output_name = "instances_train.json",
            categories  = MOT_CATEGORIES,
        )
        converter.convert_mot_format("train")
        converter.save()

        # SoccerNet-GSR — 2 classes
        converter = UniversalToCOCO(
            data_root   = "/mnt/data/data/sn/SoccerNetGS/gamestate-2024",
            output_name = "sn_train_coco.json",
            categories  = SN_CATEGORIES,
        )
        converter.convert_soccernet_gsr("train")
        converter.save()
    """

    def __init__(self, data_root: str, output_name: str, categories: list):
        self.data_root = data_root
        self.coco = {
            "images":      [],
            "annotations": [],
            "categories":  categories,   # caller decides which schema to use
        }
        self.output_path = os.path.join(data_root, output_name)
        self.img_id = 0
        self.ann_id = 0

    # ------------------------------------------------------------------
    # Core helpers
    # ------------------------------------------------------------------

    def add_image(self, relative_path: str, height: int, width: int) -> int:
        """Register one image and return its assigned COCO image id."""
        self.img_id += 1
        self.coco["images"].append({
            "id":        self.img_id,
            "file_name": relative_path,
            "height":    height,
            "width":     width,
        })
        return self.img_id

    def add_ann(self, image_id: int, bbox: list, category_id: int = 1):
        """
        Register one bounding box annotation.

        Args:
            image_id:    COCO image id (returned by add_image).
            bbox:        [x, y, w, h] in pixels, top-left origin.
            category_id: 1-indexed, must exist in self.coco['categories'].
        """
        self.ann_id += 1
        self.coco["annotations"].append({
            "id":          self.ann_id,
            "image_id":    image_id,
            "category_id": category_id,
            "bbox":        bbox,
            "area":        bbox[2] * bbox[3],
            "iscrowd":     0,
        })

    def save(self):
        os.makedirs(os.path.dirname(self.output_path), exist_ok=True)
        with open(self.output_path, "w") as f:
            json.dump(self.coco, f)
        print(f"Saved {len(self.coco['images']):,} images, "
              f"{len(self.coco['annotations']):,} annotations → {self.output_path}")

    # ------------------------------------------------------------------
    # MOT Challenge format  (MOT17 / MOT20 / SportsMOT)
    # ------------------------------------------------------------------

    def convert_mot_format(self, split: str):
        """
        Converts a MOT-challenge-format dataset split to COCO.

        Expected structure:
            <data_root>/<split>/<SEQ>/
                img1/000001.jpg ...
                gt/gt.txt           (absent for test splits)
                seqinfo.ini

        gt.txt columns (comma-separated):
            frame_id, track_id, x, y, w, h, conf, class_id, visibility

        Filtering:
            conf == 0    → ignore/distractor region, skipped
            class_id != 1 → non-pedestrian, skipped
            w or h < 1   → degenerate box, skipped
        """
        split_path = os.path.join(self.data_root, split)
        if not os.path.exists(split_path):
            print(f"  Warning: split folder not found: {split_path}, skipping.")
            return

        sequences = sorted([
            d for d in os.listdir(split_path)
            if os.path.isdir(os.path.join(split_path, d))
        ])

        for seq in tqdm(sequences, desc=f"MOT [{split}]"):
            seq_path = os.path.join(split_path, seq)
            img_dir  = os.path.join(seq_path, "img1")
            gt_file  = os.path.join(seq_path, "gt", "gt.txt")

            # --- image dimensions: try seqinfo.ini first, fall back to imread ---
            h, w = self._get_dimensions(seq_path, img_dir)
            if h is None:
                continue

            # --- register all images and build frame_num → coco_id map ---
            frame_map: dict[int, int] = {}
            for img_name in sorted(os.listdir(img_dir)):
                if not img_name.lower().endswith((".jpg", ".jpeg", ".png")):
                    continue
                rel_p    = os.path.join(split, seq, "img1", img_name)
                coco_id  = self.add_image(rel_p, h, w)
                frame_num = int(os.path.splitext(img_name)[0])
                frame_map[frame_num] = coco_id

            # --- parse annotations (absent for test splits) ---
            if not os.path.exists(gt_file):
                continue

            with open(gt_file, "r") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    p = line.split(",")
                    try:
                        conf      = int(float(p[6]))
                        class_id  = int(p[7])
                        frame_num = int(p[0])
                        x, y, bw, bh = float(p[2]), float(p[3]), float(p[4]), float(p[5])
                    except (IndexError, ValueError):
                        continue  # malformed line

                    if conf == 0:       # ignore/distractor region
                        continue
                    if class_id != 1:  # keep pedestrian/player only
                        continue
                    if bw < 1 or bh < 1:  # degenerate box
                        continue

                    coco_img_id = frame_map.get(frame_num)
                    if coco_img_id is None:
                        continue

                    # category_id=1 (player) — MOT only has one class
                    self.add_ann(coco_img_id, [x, y, bw, bh], category_id=1)

    def _get_dimensions(self, seq_path: str, img_dir: str):
        """
        Returns (height, width). Reads seqinfo.ini first (fast),
        falls back to imread on the first image.
        Returns (None, None) if unreadable.
        """
        seqinfo = os.path.join(seq_path, "seqinfo.ini")
        if os.path.exists(seqinfo):
            cfg = {}
            with open(seqinfo) as f:
                for line in f:
                    if "=" in line:
                        k, _, v = line.partition("=")
                        cfg[k.strip()] = v.strip()
            if "imHeight" in cfg and "imWidth" in cfg:
                return int(cfg["imHeight"]), int(cfg["imWidth"])

        # fallback: read first image
        imgs = sorted([
            f for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ])
        if not imgs:
            print(f"  Warning: no images in {img_dir}, skipping.")
            return None, None
        img = cv2.imread(os.path.join(img_dir, imgs[0]))
        if img is None:
            print(f"  Warning: cannot read {imgs[0]}, skipping.")
            return None, None
        return img.shape[:2]

    # ------------------------------------------------------------------
    # SoccerNet-GSR
    # ------------------------------------------------------------------

    def convert_soccernet_gsr(self, split: str):
        """
        Converts SoccerNet GameState Reconstruction (GSR) v1.3 to COCO.

        Expected structure:
            <data_root>/
                <split>/
                    sequences_info.json    ← inside split folder
                    <SEQ_NAME>/
                        img1/<frame>.jpg
                        Labels-GameState.json

        GSR category_id → unified COCO category_id:
            1 (player)     → 1
            2 (goalkeeper) → 1   (same detection class as player)
            3 (referee)    → 1
            4 (ball)       → 2
        """
        info_file = os.path.join(self.data_root, split, "sequences_info.json")
        if not os.path.exists(info_file):
            raise FileNotFoundError(
                f"sequences_info.json not found at {info_file}.\n"
                f"Expected at: <data_root>/<split>/sequences_info.json"
            )

        with open(info_file, "r") as f:
            all_info = json.load(f)

        # GSR uses "validation" internally; accept common aliases
        key = "validation" if split in ("valid", "val") else split
        sequences = all_info.get(key, [])
        if not sequences:
            print(f"  Warning: no sequences for split '{key}' in sequences_info.json")
            return

        for seq in tqdm(sequences, desc=f"SoccerNet [{split}]"):
            seq_name   = seq["name"]
            seq_dir    = os.path.join(self.data_root, split, seq_name)
            label_file = os.path.join(seq_dir, "Labels-GameState.json")

            if not os.path.exists(label_file):
                print(f"  Warning: missing labels for {seq_name}, skipping.")
                continue

            with open(label_file, "r") as f:
                data = json.load(f)

            # 1. Register images → build SoccerNet image_id → COCO image_id map
            sn_id_to_coco_id: dict[str, int] = {}
            for img_info in data.get("images", []):
                rel_p   = os.path.join(split, seq_name, "img1", img_info["file_name"])
                coco_id = self.add_image(rel_p, img_info["height"], img_info["width"])
                sn_id_to_coco_id[str(img_info["image_id"])] = coco_id

            # 2. Register annotations
            for ann in data.get("annotations", []):
                cat_id = ann.get("category_id")

                # map GSR categories → unified 1-indexed COCO categories
                if cat_id in (1, 2, 3):
                    unified_cat = 1   # player
                elif cat_id == 4:
                    unified_cat = 2   # ball
                else:
                    continue

                coco_img_id = sn_id_to_coco_id.get(str(ann.get("image_id")))
                if coco_img_id is None:
                    continue

                box = ann.get("bbox_image")  # GSR pixel bbox: {x, y, w, h}
                if not box:
                    continue
                if box["w"] < 5 or box["h"] < 5:
                    continue

                self.add_ann(
                    coco_img_id,
                    [box["x"], box["y"], box["w"], box["h"]],
                    unified_cat,
                )


# =============================================================================
# Entry points
# =============================================================================

if __name__ == "__main__":
    
    # # --- SportsMOT — 1 class (player only) ---
    # SPORTS_ROOT = "/mnt/data/data/sportsmot_publish/dataset"
    # SPORTS_OUT  = "/mnt/data/trak_out/sportsmot" # Where to save the JSONs

    # for split in ["train", "val", "test"]:
    #     converter = UniversalToCOCO(
    #         data_root   = SPORTS_ROOT,
    #         output_name = f"sportsmot_{split}.json",
    #         categories  = MOT_CATEGORIES,
    #     )
    #     # Manually override output path to our trak_out folder
    #     converter.output_path = os.path.join(SPORTS_OUT, f"sportsmot_{split}.json")
    #     converter.convert_mot_format(split)
    #     converter.save()

    # # --- MOT20 — 1 class (player only) ---
    # MOT20_ROOT = "/mnt/data/data/SportsMOT/MOT20"
    # MOT20_OUT  = "/mnt/data/trak_out/mot20"

    # for split in ["train", "test"]:
    #     converter = UniversalToCOCO(
    #         data_root   = MOT20_ROOT,
    #         output_name = f"instances_{split}.json",
    #         categories  = MOT_CATEGORIES,       # ← 1 class only
    #     )
    #     converter.output_path = os.path.join(MOT20_OUT, f"instances_{split}.json")
    #     converter.convert_mot_format(split)
    #     converter.save()

    # --- SoccerNet-GSR — 2 classes (player + ball) ---
    SN_ROOT = "/mnt/data/data/sn/SoccerNetGS/gamestate-2024"
    SN_OUT  = "/mnt/data/Dataset_Json_coco_format/SoccerNet"

    for split in ["train", "test", "valid"]:
        converter = UniversalToCOCO(
            data_root   = SN_ROOT,
            output_name = f"sn_{split}_coco.json",
            categories  = SN_CATEGORIES,        # ← 2 classes
        )
        converter.output_path = os.path.join(SN_OUT, f"sn_{split}_coco.json")
        converter.convert_soccernet_gsr(split)
        converter.save()