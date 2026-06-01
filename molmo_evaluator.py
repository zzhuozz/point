import os
import warnings
warnings.filterwarnings("ignore")
import json
import argparse
import random
import csv
import re  # Add explicit import for re
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional, Union
import numpy as np
from PIL import Image, ImageDraw
from dotenv import load_dotenv
import io

import torch
from transformers import (
    AutoProcessor, 
    AutoTokenizer, 
    GenerationConfig,
    AutoModelForVision2Seq,
    AutoModelForImageTextToText  #  替换为 Molmo2 的专属模具！
)
import base64

# Load environment variables
load_dotenv()

# Constants
IMAGES_DIR = Path("images")
MASKS_DIR = Path("masks")
POINT_ON_MASK_DIR = Path("point_on_mask")

# Create the point_on_mask directory if it doesn't exist
POINT_ON_MASK_DIR.mkdir(exist_ok=True, parents=True)

# Load the image_filename to points mapping from CSV file
IMAGE_POINTS_MAP = {}
try:
    with open('pixmo_metadata.csv', 'r') as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            if row['points'] and row['points'] != '[]':
                IMAGE_POINTS_MAP[row['image_filename']] = json.loads(row['points'])
    print(f"Loaded points data for {len(IMAGE_POINTS_MAP)} images from pixmo_metadata.csv")
except Exception as e:
    print(f"Error loading pixmo_metadata.csv: {e}")
    IMAGE_POINTS_MAP = {}

# Available models
OPENAI_MODELS = ["gpt-4o", "gpt-4o-mini", "gpt-4.1-mini", "gpt-4.1-nano"]
GEMINI_MODELS = ["gemini-2.5-flash-preview-04-17", "gemini-2.5-pro-preview-05-06","gemini-2.0-flash", "gemini-2.0-flash-lite", "gemini-1.5-flash", "gemini-1.5-flash-8b", "gemini-1.5-pro"]
MOLMO_MODELS = ["Molmo-7B-D-0924", "Molmo-7B-O-0924", "Molmo-72B-0924"]
QWEN_MODELS = ["Qwen2.5-VL-7B-Instruct"]
LLAVA_MODELS = ["llava-onevision-qwen2-7b-ov-hf"]
CLAUDE_MODELS = ["claude-3-7-sonnet-20250219"]
GROK_MODELS = ["grok-2-vision-latest"]

# Use local models
USE_LOCAL_MODELS = True
if USE_LOCAL_MODELS:
    SAVED_MODELS_DIR = Path(os.getenv("SAVED_MODELS_DIR", "models"))
    SAVED_MODELS_DIR.mkdir(exist_ok=True, parents=True)
else:
    SAVED_MODELS_DIR = None

# Initialize Molmo model and processor (lazy loading)
molmo_model = None
molmo_processor = None

def print_complete_prompt(system_content, user_content, model_name, image_path):
    """Print the complete prompt including system content and user content."""
    print("\n" + "="*80)
    print(f"COMPLETE PROMPT FOR {model_name} ON {image_path}:")
    print("-"*80)
    if system_content:
        print(f"SYSTEM CONTENT:\n{system_content}")
        print("-"*80)
    print(f"USER CONTENT:\n{user_content}")
    print("="*80 + "\n")

# def initialize_molmo(model_name="allenai/Molmo-7B-D-0924"):
#     """Initialize Molmo model and processor if not already initialized."""
#     global molmo_model, molmo_processor
    
#     if molmo_model is None or molmo_processor is None:
#         model_short_name = model_name.split('/')[-1]
        
#         if USE_LOCAL_MODELS:
#             local_model_dir = SAVED_MODELS_DIR / model_short_name
#             if not local_model_dir.exists():
#                 # 如果没找到，尝试直接把传入的 model_name 当绝对路径处理
#                 if Path(model_name).exists():
#                     local_model_dir = Path(model_name)
#                 else:
#                     raise ValueError(f"Model directory does not exist: {local_model_dir}.")
            
#             print(f"Loading Molmo model from local directory: {local_model_dir}")
            
#             molmo_processor = AutoProcessor.from_pretrained(
#                 local_model_dir,
#                 trust_remote_code=True,
#                 torch_dtype=torch.bfloat16, 
#                 device_map='auto'
#             )
            
#             #  
#             molmo_model = AutoModelForImageTextToText.from_pretrained(
#                 local_model_dir,
#                 trust_remote_code=True,
#                 torch_dtype=torch.bfloat16, 
#                 device_map='auto'
#             )
#         else:
#             print(f"Loading Molmo model from Hugging Face: {model_name}")
#             molmo_processor = AutoProcessor.from_pretrained(
#                 model_name,
#                 trust_remote_code=True,
#                 torch_dtype=torch.bfloat16,
#                 device_map='auto'
#             )
#             
#             molmo_model = AutoModelForImageTextToText.from_pretrained(
#                 model_name,
#                 trust_remote_code=True,
#                 torch_dtype=torch.bfloat16,
#                 device_map='auto'
#             )
        
#     return molmo_model, molmo_processor

def initialize_molmo(model_name="allenai/Molmo-7B-D-0924"):
    """Initialize Molmo model and processor if not already initialized."""
    global molmo_model, molmo_processor
    
    if molmo_model is None or molmo_processor is None:
        model_short_name = model_name.split('/')[-1]
        
        if USE_LOCAL_MODELS:
            local_model_dir = SAVED_MODELS_DIR / model_short_name
            if not local_model_dir.exists():
                if Path(model_name).exists():
                    local_model_dir = Path(model_name)
                else:
                    raise ValueError(f"Model directory does not exist: {local_model_dir}.")
            
            print(f"Loading Molmo model from local directory: {local_model_dir}")
            
            molmo_processor = AutoProcessor.from_pretrained(
                local_model_dir,
                trust_remote_code=True
            )
            
            
            molmo_model = AutoModelForImageTextToText.from_pretrained(
                local_model_dir,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16
            ).to("cuda")
            
        else:
            print(f"Loading Molmo model from Hugging Face: {model_name}")
            
            molmo_processor = AutoProcessor.from_pretrained(
                model_name,
                trust_remote_code=True
            )
            
          
            molmo_model = AutoModelForImageTextToText.from_pretrained(
                model_name,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16
            ).to("cuda")
            
    return molmo_model, molmo_processor

def get_original_points_info(image_path, category):
    original_points_info = ""
    if category != "steerable":
        return original_points_info
    image_filename = os.path.basename(image_path)
    if image_filename not in IMAGE_POINTS_MAP:
        return original_points_info
    img = Image.open(image_path)
    img_width, img_height = img.size
    original_points = IMAGE_POINTS_MAP[image_filename]
    original_points_in_pixels = []
    for point in original_points:
        pixel_x = point["x"] * img_width / 100
        pixel_y = point["y"] * img_height / 100
        original_points_in_pixels.append(f"[{pixel_x:.1f}, {pixel_y:.1f}]")
    if original_points_in_pixels:
        original_points_str = ", ".join(original_points_in_pixels)
        original_points_info = f"\nThe image contains an existing original point at pixel coordinates: {original_points_str}.\nThe query refers to this existing point."
    return original_points_info

def extract_points(text, image_w, image_h):
    # 官方原有的旧版提取逻辑作为兜底
    all_points = []
    for match in re.finditer(r"Click\(([0-9]+\.[0-9]), ?([0-9]+\.[0-9])\)", text):
        try: point = [float(match.group(i)) for i in range(1, 3)]
        except ValueError: pass
        else:
            point = np.array(point)
            if np.max(point) > 100: continue
            point /= 100.0
            point = point * np.array([image_w, image_h])
            all_points.append(point)
    for match in re.finditer(r"\(([0-9]+\.[0-9]),? ?([0-9]+\.[0-9])\)", text):
        try: point = [float(match.group(i)) for i in range(1, 3)]
        except ValueError: pass
        else:
            point = np.array(point)
            if np.max(point) > 100: continue
            point /= 100.0
            point = point * np.array([image_w, image_h])
            all_points.append(point)
    for match in re.finditer(r'x\d*="\s*([0-9]+(?:\.[0-9]+)?)"\s+y\d*="\s*([0-9]+(?:\.[0-9]+)?)"', text):
        try: point = [float(match.group(i)) for i in range(1, 3)]
        except ValueError: pass
        else:
            point = np.array(point)
            if np.max(point) > 100: continue
            point /= 100.0
            point = point * np.array([image_w, image_h])
            all_points.append(point)
    for match in re.finditer(r'(?:\d+|p)\s*=\s*([0-9]{3})\s*,\s*([0-9]{3})', text):
        try: point = [int(match.group(i)) / 10.0 for i in range(1, 3)]
        except ValueError: pass
        else:
            point = np.array(point)
            if np.max(point) > 100: continue
            point /= 100.0
            point = point * np.array([image_w, image_h])
            all_points.append(point)
    return all_points

def call_molmo(image_path, object_name, model_name="allenai/Molmo-7B-D-0924", category=None):
    """Call Molmo model to get points for the specified object."""
    try:
        model, processor = initialize_molmo(model_name)
        image = Image.open(image_path)
        img_width, img_height = image.size
        ENABLE_COORD_HINT = False
        original_points_info = ""
        if ENABLE_COORD_HINT:
            original_points_info = get_original_points_info(image_path, category)
    
    
        prompt = f"<|image|>\npointing: {object_name}"
        if original_points_info.strip():
            prompt += f"\n{original_points_info.strip()}"
       
      
        if hasattr(processor, 'process'):
            inputs = processor.process(images=[image], text=prompt)
            inputs = {k: v.to(model.device).unsqueeze(0) for k, v in inputs.items()}
        else:
            inputs = processor(images=[image], text=prompt, return_tensors="pt")
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
        
        with torch.autocast(device_type="cuda" if torch.cuda.is_available() else "cpu", enabled=True, dtype=torch.bfloat16):
        
            output = model.generate(
                **inputs,
                max_new_tokens=200,
                pad_token_id=processor.tokenizer.eos_token_id
            )
        
        generated_tokens = output[0, inputs['input_ids'].size(1):]
        content = processor.tokenizer.decode(generated_tokens, skip_special_tokens=True)
        
       
        points_match = re.search(r'<points coords="([^"]+)">', content)
        if points_match:
            coords_str = points_match.group(1).strip().split()
            points = []
            try:
                if len(coords_str) >= 4:
                    x1000, y1000 = float(coords_str[2]), float(coords_str[3])
                    points.append({"point": [(x1000 / 1000.0) * img_width, (y1000 / 1000.0) * img_height]})
                    
                    idx = 4
                    while idx + 2 < len(coords_str):
                        x1000, y1000 = float(coords_str[idx+1]), float(coords_str[idx+2])
                        points.append({"point": [(x1000 / 1000.0) * img_width, (y1000 / 1000.0) * img_height]})
                        idx += 3
                        
                if points:
                    print(f"提取了 {len(points)} 个千分位坐标并还原为像")
                    if category != "counting" and len(points) > 1:
                        points = [points[0]]
                    return points, content
            except Exception as e:
                print(f"解析 Molmo coords 失败: {e}")

        
        # 只要字符串里出现了 1 1 开头，跟着两个数字，我们就强行认为它是坐标
        naked_match = re.search(r'(?:^|\s)1\s+1\s+(\d{1,4}(?:\.\d+)?)\s+(\d{1,4}(?:\.\d+)?)(.*)', content)
        if naked_match:
            points = []
            try:
                x1, y1 = float(naked_match.group(1)), float(naked_match.group(2))
                points.append({"point": [(x1 / 1000.0) * img_width, (y1 / 1000.0) * img_height]})
                
                rest_str = naked_match.group(3)
                # 继续往后抠 2 xxx yyy, 3 xxx yyy...
                subsequent_coords = re.findall(r'\b\d+\s+(\d{1,4}(?:\.\d+)?)\s+(\d{1,4}(?:\.\d+)?)\b', rest_str)
                for sx, sy in subsequent_coords:
                    points.append({"point": [(float(sx) / 1000.0) * img_width, (float(sy) / 1000.0) * img_height]})
                
                if points:
                    print(f"强行抠出了 {len(points)} 个裸坐标")
                    if category != "counting" and len(points) > 1:
                        points = [points[0]]
                    return points, content
            except Exception:
                pass

        # 兜底：官方的原版正则解析逻辑
        extracted_points = extract_points(content, img_width, img_height)
        if extracted_points:
            points = [{"point": [float(p[0]), float(p[1])]} for p in extracted_points]
            if category != "counting" and len(points) > 1:
                points = [points[0]]
            return points, content
            
        return [], content
    except Exception as e:
        print(f"Error calling {model_name} on {image_path}: {e}")
        return [], str(e)

def load_mask(mask_path):
    try:
        mask_img = Image.open(mask_path)
        mask_array = np.array(mask_img)
        if len(mask_array.shape) == 2:
            binary_mask = mask_array > 127
        elif len(mask_array.shape) == 3:
            binary_mask = np.any(mask_array > 127, axis=2)
        else:
            raise ValueError(f"Unexpected mask shape: {mask_array.shape}")
        return binary_mask
    except Exception as e:
        print(f"Error loading mask {mask_path}: {e}")
        return None

def is_point_in_mask(point, mask, img_width, img_height):
    if mask is None or point is None: return False
    x, y = point["point"]
    pixel_x = int(x)
    pixel_y = int(y)
    if pixel_y < 0 or pixel_y >= img_height or pixel_x < 0 or pixel_x >= img_width:
        return False
    return mask[pixel_y, pixel_x]

def visualize_points_on_mask(image_path, mask, points, output_path, img_width, img_height):
    try:
        mask_vis = np.zeros((img_height, img_width, 3), dtype=np.uint8)
        mask_vis[mask] = 255
        mask_image = Image.fromarray(mask_vis, mode="RGB")
        draw = ImageDraw.Draw(mask_image)
        for point in points:
            x, y = point["point"]
            pixel_x, pixel_y = int(x), int(y)
            point_size = max(5, min(img_width, img_height) // 100)
            draw.line((pixel_x - point_size, pixel_y, pixel_x + point_size, pixel_y), fill=(255, 0, 0), width=3)
            draw.line((pixel_x, pixel_y - point_size, pixel_x, pixel_y + point_size), fill=(255, 0, 0), width=3)
            draw.ellipse((pixel_x - point_size, pixel_y - point_size, pixel_x + point_size, pixel_y + point_size), outline=(255, 0, 0), width=2)
        mask_image.save(output_path)
        return True
    except Exception as e:
        print(f"Error creating visualization: {e}")
        return False

def evaluate_model(model_name, model_type, progress_callback=None, resume=True):
    try:
        with open("data.json", "r") as f:
            data = json.load(f)
    except Exception as e:
        print(f"Error loading data.json: {e}")
        return
    
    if model_type.lower() == "molmo":
        if not model_name.startswith("allenai/") and not Path(model_name).exists():
            # 这里允许它是一个本地路径
            model_name = f"allenai/{model_name}"
        model_func = call_molmo
    else:
        print(f"Unknown model type: {model_type}")
        return
    
    # Define results file name
    model_safe_name = model_name.replace('/', '_').replace('\\', '_')
    results_file = f"results_{model_type}_{model_safe_name}_simple_prompt.json"
    if not os.path.exists("static_results"):
        os.makedirs("static_results")
    results_file = f"static_results/{results_file}"
    
  
    if resume and os.path.exists(results_file):
        try:
            with open(results_file, "r") as f:
                results = json.load(f)
            print(f"Resuming from existing results file with {results.get('success', 0)} successes")
            processed_images = set(detail["image"] for detail in results.get("details", []))
            # 兼容旧版本的 json，如果没有 category_stats 就建一个
            if "category_stats" not in results:
                results["category_stats"] = {}
        except Exception as e:
            results = {"total": 0, "success": 0, "failure": 0, "details": [], "category_stats": {}}
            processed_images = set()
    else:
        results = {"total": 0, "success": 0, "failure": 0, "details": [], "category_stats": {}}
        processed_images = set()
    
    item_count = 0
    for i, item in enumerate(data):
        if "mask_filename" not in item: continue
        image_filename = item["image_filename"]
        
        if image_filename in processed_images:
            continue
            
        category = str(item.get("category", "unknown")).lower()
   
        if category not in results["category_stats"]:
            results["category_stats"][category] = {"total": 0, "success": 0, "failure": 0}
            
        results["total"] += 1
        results["category_stats"][category]["total"] += 1
        item_count += 1
        
        image_path = None
        if category and category != "unknown":
            category_dir = IMAGES_DIR / category
            potential_path = category_dir / image_filename
            if category_dir.is_dir() and potential_path.exists():
                image_path = str(potential_path)
        
        if image_path is None:
            results["failure"] += 1
            results["category_stats"][category]["failure"] += 1
            results["details"].append({"image": image_filename, "category": category, "success": False, "reason": f"Image not found"})
            continue
        
        mask_filename = item["mask_filename"]
        mask_path = MASKS_DIR / mask_filename
        if not mask_path.exists():
            results["failure"] += 1
            results["category_stats"][category]["failure"] += 1
            results["details"].append({"image": image_filename, "category": category, "success": False, "reason": "Mask not found"})
            continue
        
        query = item["user_input"]
        expected_count = item.get("count", 1)
        
        try:
            img = Image.open(image_path)
            img_width, img_height = img.size
        except Exception as e:
            results["failure"] += 1
            results["category_stats"][category]["failure"] += 1
            results["details"].append({"image": image_filename, "category": category, "success": False, "reason": "Error loading image"})
            continue
        
        try:
            mask = load_mask(mask_path)
            if mask is None: raise ValueError("Failed to load mask")
        except Exception as e:
            results["failure"] += 1
            results["category_stats"][category]["failure"] += 1
            results["details"].append({"image": image_filename, "category": category, "success": False, "reason": "Error loading mask"})
            continue
        
        try:
            print(f"Testing {model_name} on image {image_filename} [{category.upper()}] with query: '{query}'")
            points, raw_text = model_func(image_path, query, model_name, category)
            if not points:
                results["failure"] += 1
                results["category_stats"][category]["failure"] += 1
                results["details"].append({"image": image_filename, "category": category, "success": False, "reason": "No points returned", "raw_output": raw_text})
                continue
            
            vis_filename = f"{Path(image_filename).stem}_{model_type}_{model_safe_name}.jpg"
            vis_path = POINT_ON_MASK_DIR / vis_filename
            visualize_points_on_mask(image_path, mask, points, vis_path, img_width, img_height)
            
            if category == "counting" and len(points) != expected_count:
                results["failure"] += 1
                results["category_stats"][category]["failure"] += 1
                results["details"].append({"image": image_filename, "category": category, "success": False, "reason": f"Count mismatch", "raw_output": raw_text})
                continue
            
            points_in_mask = True
            for point in points:
                if not is_point_in_mask(point, mask, img_width, img_height):
                    points_in_mask = False
                    break
            
            if points_in_mask:
                results["success"] += 1
                results["category_stats"][category]["success"] += 1
                results["details"].append({"image": image_filename, "category": category, "success": True, "points_count": len(points), "visualization": str(vis_path), "raw_output": raw_text})
            else:
                results["failure"] += 1
                results["category_stats"][category]["failure"] += 1
                results["details"].append({"image": image_filename, "category": category, "success": False, "reason": "Points outside mask", "visualization": str(vis_path), "raw_output": raw_text})
        except Exception as e:
            results["failure"] += 1
            results["category_stats"][category]["failure"] += 1
            results["details"].append({"image": image_filename, "category": category, "success": False, "reason": f"Processing error: {e}", "raw_output": "ERROR"})
        
        if item_count % 100 == 0:
            if results["total"] > 0:
                success_rate = results["success"] / results["total"] * 100
                print(f"\nIntermediate overall success rate: {success_rate:.2f}%")
            with open(results_file, "w") as f:
                json.dump(results, f, indent=2)
    
   
    if results["total"] > 0:
        success_rate = results["success"] / results["total"] * 100
        print(f"\n" + "="*50)
        print(f"EVALUATION RESULTS FOR: {model_name.split('/')[-1]}")
        print(f"="*50)
        print(f"Overall Total Images: {results['total']}")
        print(f"Overall Success: {results['success']} | Overall Failure: {results['failure']}")
        print(f"OVERALL ACCURACY: {success_rate:.2f}%")
        print(f"-"*50)
        print(f"BREAKDOWN BY CATEGORY:")
        
        for cat, stats in results.get("category_stats", {}).items():
            if stats["total"] > 0:
                cat_acc = stats["success"] / stats["total"] * 100
                print(f"  ➤ [{cat.upper():<12}] Total: {stats['total']:<4} | Success: {stats['success']:<4} | Acc: {cat_acc:.2f}%")
        print(f"="*50 + "\n")
        
        with open(results_file, "w") as f:
            json.dump(results, f, indent=2)
    
    return results

def main():
    parser = argparse.ArgumentParser(description="Evaluate model performance on point prediction tasks")
    parser.add_argument("--model", required=True, help="Model name to evaluate (can be a local absolute path like /public/home/.../molmo2_native_sft_final)")
    parser.add_argument("--type", required=True, choices=["molmo"], help="Model type (must be molmo for this script)")
    parser.add_argument("--resume", action="store_true", help="Resume from previous evaluation state if available")
    parser.add_argument("--no-resume", dest="resume", action="store_false", help="Start evaluation from beginning")
    parser.set_defaults(resume=True)
    
    args = parser.parse_args()
    
    evaluate_model(args.model, args.type, resume=args.resume)

if __name__ == "__main__":
    main()