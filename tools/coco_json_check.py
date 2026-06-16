import json
import os

# SET THESE PATHS
JSON_PATH = "//mnt/data/Dataset_Json_coco_format/SoccerNet/sn_valid_coco.json"
IMG_ROOT  =  "/mnt/data/data/sn/SoccerNetGS/gamestate-2024"   #"/mnt/data/data/sportsmot_publish/dataset"

def verify_coco(json_path, img_root):
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    print(f"--- Checking: {json_path} ---")
    print(f"Images: {len(data['images'])}")
    print(f"Annotations: {len(data['annotations'])}")
    print(f"Categories: {data['categories']}")

    # 1. Check a sample image path
    if data['images']:
        sample_img = data['images'][0]
        full_path = os.path.join(img_root, sample_img['file_name'])
        if os.path.exists(full_path):
            print(f"✅ Image Path OK: {full_path}")
        else:
            print(f"❌ BROKEN PATH: {full_path}")
            print("Check if your 'file_name' in JSON includes 'train/' or 'val/' prefix.")

    # 2. Check for zero-size boxes
    zero_boxes = [a for a in data['annotations'] if a['bbox'][2] <= 0 or a['bbox'][3] <= 0]
    if zero_boxes:
        print(f"⚠️ Warning: Found {len(zero_boxes)} annotations with 0 width or height.")
    else:
        print("✅ All bounding boxes have valid dimensions.")

    # 3. Check for out-of-bounds boxes (simple check)
    img_map = {img['id']: img for img in data['images']}
    oob_count = 0
    for ann in data['annotations'][:1000]: # Check first 1000 for speed
        img = img_map[ann['image_id']]
        x, y, w, h = ann['bbox']
        if x + w > img['width'] or y + h > img['height']:
            oob_count += 1
    if oob_count > 0:
        print(f"⚠️ Note: Some boxes might exceed image boundaries ({oob_count} in first 1000). YOLOX usually clips these.")

verify_coco(JSON_PATH, IMG_ROOT)