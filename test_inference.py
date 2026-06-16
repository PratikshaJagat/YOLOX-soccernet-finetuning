# import os
# import cv2
# import torch
# from tqdm import tqdm

# # Since this script is INSIDE the YOLOX folder, we can import directly
# from yolox.utils import postprocess, vis
# from exps.sports.sports_exp import Exp 

# def test_mot20(ckpt_path, data_dir, output_dir):
#     exp = Exp()
#     # Explicitly set to 1 class as per your finetuning
#     exp.num_classes = 1 
#     exp.test_conf = 0.5
#     exp.nmsthre = 0.5
#     exp.test_size = (864, 1536)

#     model = exp.get_model()
#     model.cuda()
#     model.eval()

#     # Load your finetuned weights
#     ckpt = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
#     model.load_state_dict(ckpt["model"])

#     os.makedirs(output_dir, exist_ok=True)
    
#     # Locate MOT20 test images
#     img_list = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith('.jpg')]
    
#     for img_path in tqdm(img_list[:10]):
#         img_raw = cv2.imread(img_path)
#         img, ratio = exp.preprocess(inputs= img_raw, targets= None , tsize= exp.test_size)
#         img = torch.from_numpy(img).unsqueeze(0).float().cuda()
#         
#         with torch.no_grad():
#             outputs = model(img)
#             outputs = postprocess(outputs, exp.num_classes, exp.test_conf, exp.nmsthre)

#         if outputs[0] is not None:
#             output = outputs[0].cpu().numpy()
#             bboxes = output[:, 0:4] / ratio
#             cls_ids = output[:, 6]
#             scores = output[:, 4] * output[:, 5]

#             # Single class visualization
#             result_img = vis(img_raw, bboxes, scores, cls_ids, exp.test_conf, ("player",))
#             cv2.imwrite(os.path.join(output_dir, os.path.basename(img_path)), result_img)

# if __name__ == "__main__":
#     # Adjust these paths to your absolute paths
#     CKPT = "/home/sap/Documents/Projects/SportsVid/Finetuning/YOLOX/YOLOX_outputs/yolox_l_sportsmot/last_epoch_ckpt.pth"
#     DATA = "/mnt/data/data/sportsmot_publish/dataset/test/v_-9kabh1K8UA_c008/img1"
#     OUT = "/mnt/data/Finetuned_Checkpoints_and_Config/yolox_l/SportsMot/test_inference_output"
#     test_mot20(CKPT, DATA, OUT)






# import os
# import cv2
# import torch
# import numpy as np
# from tqdm import tqdm

# # Standard YOLOX imports
# from yolox.utils import postprocess, vis
# from yolox.data import ValTransform
# from exps.sports.sports_exp import Exp 

# def test_inference(ckpt_path, data_dir, output_dir):
#     # 1. Setup Experiment
#     exp = Exp()
#     exp.num_classes = 1 
#     exp.test_conf = 0.4
#     exp.nmsthre = 0.45
#     # Force size to a multiple of 32 to avoid the 45 vs 46 error
#     exp.test_size = (896, 1536) 

#     # 2. Build and Load Model
#     model = exp.get_model()
#     model.cuda()
#     model.eval()

#     print(f"Loading checkpoint: {ckpt_path}")
#     ckpt = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
#     model.load_state_dict(ckpt["model"])

#     # 3. Setup Preprocessor (The official way)
#     # This handles the BGR->RGB, Resizing, Padding, and CHW permute
#     preproc = ValTransform(legacy=False)

#     os.makedirs(output_dir, exist_ok=True)
#     img_list = [os.path.join(data_dir, f) for f in os.listdir(data_dir) if f.endswith(('.jpg', '.png'))]
    
#     print(f"Starting inference on {len(img_list[:10])} images...")

#     for img_path in tqdm(img_list[:10]):
#         img_raw = cv2.imread(img_path)
#         if img_raw is None:
#             continue

#         # ValTransform returns (tensor_as_numpy, None)
#         # It handles the math to keep the network happy
#         img, _ = preproc(img_raw, None, exp.test_size)
        
#         # Convert to tensor and add batch dimension [1, 3, 896, 1536]
#         img = torch.from_numpy(img).unsqueeze(0).float().cuda()

#         with torch.no_grad():
#             outputs = model(img)
#             outputs = postprocess(outputs, exp.num_classes, exp.test_conf, exp.nmsthre)

#         if outputs[0] is not None:
#             output = outputs[0].cpu().numpy()
            
#             # Calculate the scale ratio manually for visualization
#             # ratio = min(test_size / original_size)
#             ratio = min(exp.test_size[0] / img_raw.shape[0], exp.test_size[1] / img_raw.shape[1])
            
#             bboxes = output[:, 0:4] / ratio
#             cls_ids = output[:, 6]
#             scores = output[:, 4] * output[:, 5]

#             # Visualize and save
#             result_img = vis(img_raw, bboxes, scores, cls_ids, exp.test_conf, ("player",))
#             cv2.imwrite(os.path.join(output_dir, os.path.basename(img_path)), result_img)

# if __name__ == "__main__":
#     # Ensure these paths are correct
#     CKPT = "/mnt/data/Finetuned_Checkpoints_and_Config/yolox_l/soccernet/yolox_l_soccernet/best_ckpt.pth" #    "/home/sap/Documents/Projects/SportsVid/Finetuning/YOLOX/YOLOX_outputs/yolox_l_sportsmot/last_epoch_ckpt.pth"
#     DATA =  "/mnt/data/data/sn/SoccerNetGS/gamestate-2024/test"    #    "/mnt/data/data/sportsmot_publish/dataset/test/v_-9kabh1K8UA_c008/img1"
#     OUT = "/mnt/data/Finetuned_Checkpoints_and_Config/yolox_l/soccernet/test_inference_output" #   "/mnt/data/Finetuned_Checkpoints_and_Config/yolox_l/SportsMot/test_inference_output"
    
#     test_inference(CKPT, DATA, OUT)


import os
import cv2
import torch
import json
import numpy as np
from glob import glob
from tqdm import tqdm

# Standard YOLOX imports
from yolox.utils import postprocess, vis
from yolox.data import ValTransform
from exps.sports.sports_exp import Exp 

def test_inference_with_ball(ckpt_path, data_dir, output_dir):
    # 1. Setup Experiment for 2 classes (player and ball)
    exp = Exp()
    exp.num_classes = 2  
    exp.test_conf = 0.4
    exp.nmsthre = 0.45
    exp.test_size = (896, 1536) 

    # 2. Build and Load Model
    model = exp.get_model()
    model.cuda()
    model.eval()

    print(f"Loading checkpoint: {ckpt_path}")
    ckpt = torch.load(ckpt_path, map_location="cuda:0", weights_only=False)
    model.load_state_dict(ckpt["model"])

    # 3. Setup Preprocessor
    preproc = ValTransform(legacy=False)
    os.makedirs(output_dir, exist_ok=True)
    
    # 4. Smart Scan: Find frames that actually contain a ball (category_id 4 in original labels)
    print("Scanning dataset labels to find sequences/frames containing the ball...")
    ball_img_paths = []
    
    # Locate all label files in the test split
    label_files = glob(os.path.join(data_dir, "**/Labels-GameState.json"), recursive=True)
    
    for label_file in label_files:
        seq_dir = os.path.dirname(label_file)
        with open(label_file, "r") as f:
            label_data = json.load(f)
            
        # Find image_ids that have a ball annotation
        ball_image_ids = set()
        for ann in label_data.get("annotations", []):
            if ann.get("category_id") == 4: # 4 is 'ball' in original SoccerNet format
                ball_image_ids.add(str(ann.get("image_id")))
                
        # Map those image_ids back to actual file paths
        for img_info in label_data.get("images", []):
            if str(img_info.get("image_id")) in ball_image_ids:
                img_path = os.path.join(seq_dir, "img1", img_info["file_name"])
                if os.path.exists(img_path):
                    ball_img_paths.append(img_path)

    if not ball_img_paths:
        print(f"Warning: No explicit ball frames found via labels. Falling back to sequential sorting.")
        ball_img_paths = sorted(glob(os.path.join(data_dir, "**/*.jpg"), recursive=True) + 
                                glob(os.path.join(data_dir, "**/*.png"), recursive=True))
    else:
        print(f"Success: Found {len(ball_img_paths)} total frames containing a ball across test sequences.")

    # Take a balanced sample (e.g., 10 images) across your found ball frames
    # Shuffling or step-sampling helps pull frames from multiple sequences like SNGS-117
    sample_indices = np.linspace(0, len(ball_img_paths) - 1, min(10, len(ball_img_paths)), dtype=int)
    target_imgs = [ball_img_paths[i] for i in sample_indices]

    print(f"Starting inference on {len(target_imgs)} targeted ball-present images...")

    for img_path in tqdm(target_imgs):
        img_raw = cv2.imread(img_path)
        if img_raw is None:
            continue

        img, _ = preproc(img_raw, None, exp.test_size)
        img = torch.from_numpy(img).unsqueeze(0).float().cuda()

        with torch.no_grad():
            outputs = model(img)
            outputs = postprocess(outputs, exp.num_classes, exp.test_conf, exp.nmsthre)

        if outputs[0] is not None:
            output = outputs[0].cpu().numpy()
            ratio = min(exp.test_size[0] / img_raw.shape[0], exp.test_size[1] / img_raw.shape[1])
            
            bboxes = output[:, 0:4] / ratio
            cls_ids = output[:, 6]
            scores = output[:, 4] * output[:, 5]

            # Output labels mapping back to our 2-class setup (0: player, 1: ball)
            result_img = vis(img_raw, bboxes, scores, cls_ids, exp.test_conf, ("player", "ball"))
            
            # Label with sequence folder name so you know which clip it came from (e.g., SNGS-117_frame.jpg)
            out_filename = "_".join(img_path.split(os.sep)[-3:])
            cv2.imwrite(os.path.join(output_dir, f"ball_target_{out_filename}"), result_img)

if __name__ == "__main__":
    CKPT = "/mnt/data/Finetuned_Checkpoints_and_Config/yolox_l/soccernet/yolox_l_soccernet/best_ckpt.pth" 
    DATA = "/mnt/data/data/sn/SoccerNetGS/gamestate-2024/test"    
    OUT = "/mnt/data/Finetuned_Checkpoints_and_Config/yolox_l/soccernet/test_inference_output" 
    
    test_inference_with_ball(CKPT, DATA, OUT)