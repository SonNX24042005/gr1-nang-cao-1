import os
import json
import csv
import argparse
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

# Try importing pycocotools
try:
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    import pycocotools.mask as mask_utils
    PYCOCOTOOLS_AVAILABLE = True
except ImportError:
    PYCOCOTOOLS_AVAILABLE = False

def create_dirs(output_dir):
    """Create directory structure for results."""
    dirs = [
        os.path.join(output_dir, 'logs'),
        os.path.join(output_dir, 'masks'),
        os.path.join(output_dir, 'visualizations'),
        os.path.join(output_dir, 'error_analysis')
    ]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
        print(f"Created/verified directory: {d}")

def calculate_box_iou(box1, box2):
    """
    Calculate Intersection over Union (IoU) of two bounding boxes.
    Boxes are in format [xmin, ymin, xmax, ymax] or [x, y, w, h] (we assume [xmin, ymin, xmax, ymax] here).
    """
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2

    # Calculate intersection coordinates
    xi1 = max(x1_1, x1_2)
    yi1 = max(y1_1, y1_2)
    xi2 = min(x2_1, x2_2)
    yi2 = min(y2_1, y2_2)

    inter_area = max(0, xi2 - xi1) * max(0, yi2 - yi1)

    # Calculate union area
    box1_area = (x2_1 - x1_1) * (y2_1 - y1_1)
    box2_area = (x2_2 - x1_2) * (y2_2 - y1_2)
    union_area = box1_area + box2_area - inter_area

    if union_area == 0:
        return 0.0
    return inter_area / union_area

def calculate_mask_iou(mask1, mask2):
    """
    Calculate Intersection over Union (IoU) of two binary masks.
    Masks are numpy arrays of the same shape (0 or 1 / True or False).
    """
    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    if union == 0:
        return 0.0
    return intersection / union

def coco_box_to_xyxy(coco_box):
    """Convert COCO bbox format [x, y, width, height] to [xmin, ymin, xmax, ymax]."""
    x, y, w, h = coco_box
    return [x, y, x + w, y + h]

def decode_mask_if_needed(segmentation, height, width):
    """
    Decode segmentation from COCO annotation or prediction format to binary numpy array.
    """
    # If it is already a numpy binary mask
    if isinstance(segmentation, np.ndarray):
        return segmentation

    if PYCOCOTOOLS_AVAILABLE:
        try:
            # Handle RLE format
            if isinstance(segmentation, dict) and 'counts' in segmentation:
                counts = segmentation['counts']
                # If counts is a list (uncompressed RLE), convert it using frPyObjects
                if isinstance(counts, list):
                    rle = mask_utils.frPyObjects(segmentation, height, width)
                    return mask_utils.decode(rle)
                # If counts is a string (compressed RLE), decode it directly
                elif isinstance(counts, str):
                    # pycocotools in python3 requires counts to be bytes string
                    seg_copy = dict(segmentation)
                    seg_copy['counts'] = counts.encode('utf-8')
                    return mask_utils.decode(seg_copy)
                elif isinstance(counts, bytes):
                    return mask_utils.decode(segmentation)
            
            # For polygon list (standard COCO GT format)
            rles = mask_utils.frPyObjects(segmentation, height, width)
            decoded = mask_utils.decode(rles)
            if len(decoded.shape) == 3:
                return np.max(decoded, axis=2)
            return decoded
        except Exception as e:
            pass # Fallback to manual decoding below if pycocotools fails

    # If it's a polygon list (standard COCO GT format) - manual fallback
    if isinstance(segmentation, list):
        mask = Image.new('L', (width, height), 0)
        draw = ImageDraw.Draw(mask)
        for poly in segmentation:
            if len(poly) >= 6: # Polygon needs at least 3 points (6 coords)
                draw.polygon(poly, fill=1)
        return np.array(mask)

    # Simple backup decoding for uncompressed RLE if pycocotools is not available - manual fallback
    if isinstance(segmentation, dict) and 'counts' in segmentation:
        counts = segmentation['counts']
        if isinstance(counts, list):
            # Simple RLE decoding
            mask = np.zeros(height * width, dtype=np.uint8)
            current_val = 0
            idx = 0
            for count in counts:
                mask[idx:idx+count] = current_val
                idx += count
                current_val = 1 - current_val
            return mask.reshape((height, width))
            
    # Return empty mask as fallback
    return np.zeros((height, width), dtype=np.uint8)

def run_coco_evaluation(gt_json_path, pred_json_path, ann_type='bbox'):
    """
    Run standard COCO evaluation using pycocotools.
    Returns the COCOeval object containing metrics.
    """
    if not PYCOCOTOOLS_AVAILABLE:
        print("[WARNING] pycocotools is not available. Skipping official COCO evaluation.")
        return None

    print(f"\n--- Running Official COCO Evaluation for '{ann_type}' ---")
    print(f"GT File: {gt_json_path}")
    print(f"Pred File: {pred_json_path}")
    
    try:
        cocoGt = COCO(gt_json_path)
        cocoDt = cocoGt.loadRes(pred_json_path)
        
        cocoEval = COCOeval(cocoGt, cocoDt, ann_type)
        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()
        return cocoEval
    except Exception as e:
        print(f"[ERROR] Failed to run COCOeval: {e}")
        return None

def analyze_errors_and_metrics(gt_json_path, pred_json_path, output_dir, prompt_type):
    """
    Perform granular IoU matching, calculate custom quantitative metrics, 
    classify error modes, and save error visualizations.
    """
    print(f"\n--- Running Custom Error Analysis for '{prompt_type}' ---")
    
    with open(gt_json_path, 'r') as f:
        gt_data = json.load(f)
    
    with open(pred_json_path, 'r') as f:
        pred_data = json.load(f)

    # Build image and category mappings
    images = {img['id']: img for img in gt_data['images']}
    categories = {cat['id']: cat['name'] for cat in gt_data['categories']}
    
    # Group Ground Truths by image_id
    gt_by_img = {}
    for ann in gt_data['annotations']:
        img_id = ann['image_id']
        if img_id not in gt_by_img:
            gt_by_img[img_id] = []
        gt_by_img[img_id].append(ann)
        
    # Group Predictions by image_id
    pred_by_img = {}
    for pred in pred_data:
        img_id = pred['image_id']
        if img_id not in pred_by_img:
            pred_by_img[img_id] = []
        pred_by_img[img_id].append(pred)

    all_matched_box_ious = []
    all_matched_mask_ious = []
    
    error_counts = {
        "semantic_miss": 0,    # GT not matched with any prediction (IoU < 0.1)
        "semantic_extra": 0,   # Prediction not matched with any GT (IoU < 0.1)
        "localization": 0,     # Matched but Box IoU is in [0.1, 0.5)
        "segmentation": 0,     # Matched Box (IoU >= 0.5) but Mask IoU is < 0.5
        "success": 0           # Matched Box (IoU >= 0.5) and Mask IoU is >= 0.5
    }

    error_details = []
    
    # Evaluate image by image
    for img_id, img_info in images.items():
        img_gt_list = gt_by_img.get(img_id, [])
        img_pred_list = pred_by_img.get(img_id, [])
        h, w = img_info['height'], img_info['width']
        
        # Track which GT and Preds are matched
        matched_gt = set()
        matched_pred = set()
        
        # Calculate pair-wise box IoUs
        pairs = []
        for g_idx, gt in enumerate(img_gt_list):
            gt_box_xyxy = coco_box_to_xyxy(gt['bbox'])
            for p_idx, pred in enumerate(img_pred_list):
                # Ensure the category matches (or class prompt matches semantics)
                if gt['category_id'] != pred['category_id']:
                    continue
                pred_box_xyxy = coco_box_to_xyxy(pred['bbox'])
                iou = calculate_box_iou(gt_box_xyxy, pred_box_xyxy)
                pairs.append((iou, g_idx, p_idx))
                
        # Sort pairs by IoU in descending order for greedy matching
        pairs.sort(key=lambda x: x[0], reverse=True)
        
        for iou, g_idx, p_idx in pairs:
            if g_idx in matched_gt or p_idx in matched_pred:
                continue
            
            # Found a match (IoU >= 0.1 is considered a semantic match candidate)
            if iou >= 0.1:
                matched_gt.add(g_idx)
                matched_pred.add(p_idx)
                
                gt_ann = img_gt_list[g_idx]
                pred_ann = img_pred_list[p_idx]
                
                # Decode masks to calculate Mask IoU
                gt_mask = decode_mask_if_needed(gt_ann.get('segmentation'), h, w)
                pred_mask = decode_mask_if_needed(pred_ann.get('segmentation'), h, w)
                mask_iou = calculate_mask_iou(gt_mask, pred_mask)
                
                all_matched_box_ious.append(iou)
                all_matched_mask_ious.append(mask_iou)
                
                # Error classification
                if iou < 0.5:
                    error_type = "localization"
                    error_counts["localization"] += 1
                elif mask_iou < 0.5:
                    error_type = "segmentation"
                    error_counts["segmentation"] += 1
                else:
                    error_type = "success"
                    error_counts["success"] += 1
                    
                error_details.append({
                    "image_id": img_id,
                    "category": categories.get(gt_ann['category_id'], "unknown"),
                    "box_iou": iou,
                    "mask_iou": mask_iou,
                    "error_type": error_type,
                    "gt_box": gt_ann['bbox'],
                    "pred_box": pred_ann['bbox']
                })
        
        # Unmatched Ground Truth (Semantic Miss)
        for g_idx, gt in enumerate(img_gt_list):
            if g_idx not in matched_gt:
                error_counts["semantic_miss"] += 1
                error_details.append({
                    "image_id": img_id,
                    "category": categories.get(gt['category_id'], "unknown"),
                    "box_iou": 0.0,
                    "mask_iou": 0.0,
                    "error_type": "semantic_miss",
                    "gt_box": gt['bbox'],
                    "pred_box": None
                })
                
        # Unmatched Predictions (Semantic Extra / False Positive)
        for p_idx, pred in enumerate(img_pred_list):
            if p_idx not in matched_pred:
                error_counts["semantic_extra"] += 1
                error_details.append({
                    "image_id": img_id,
                    "category": categories.get(pred['category_id'], "unknown"),
                    "box_iou": 0.0,
                    "mask_iou": 0.0,
                    "error_type": "semantic_extra",
                    "gt_box": None,
                    "pred_box": pred['bbox']
                })

    # Calculate summary metrics
    total_gt = sum(len(gt_by_img.get(img_id, [])) for img_id in images)
    total_pred = len(pred_data)
    
    mean_box_iou = np.mean(all_matched_box_ious) if all_matched_box_ious else 0.0
    mean_mask_iou = np.mean(all_matched_mask_ious) if all_matched_mask_ious else 0.0
    
    precision = error_counts["success"] / total_pred if total_pred > 0 else 0.0
    recall = error_counts["success"] / total_gt if total_gt > 0 else 0.0
    f1_score = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0

    print("\nCustom Metrics:")
    print(f"  Matched Box IoU: {mean_box_iou:.4f}")
    print(f"  Matched Mask IoU: {mean_mask_iou:.4f}")
    print(f"  Precision (IoU>=0.5): {precision:.4f}")
    print(f"  Recall (IoU>=0.5): {recall:.4f}")
    print(f"  F1 Score: {f1_score:.4f}")
    print(f"Error Counts breakdown:")
    for k, v in error_counts.items():
        print(f"  {k}: {v}")

    # Save details to CSV
    log_csv_path = os.path.join(output_dir, 'logs', f'error_analysis_{prompt_type}.csv')
    with open(log_csv_path, 'w', newline='') as csvfile:
        fieldnames = ['image_id', 'category', 'box_iou', 'mask_iou', 'error_type']
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for detail in error_details:
            writer.writerow({
                'image_id': detail['image_id'],
                'category': detail['category'],
                'box_iou': f"{detail['box_iou']:.4f}",
                'mask_iou': f"{detail['mask_iou']:.4f}",
                'error_type': detail['error_type']
            })
    print(f"Saved custom error analysis log to: {log_csv_path}")

    # Generate visual error reports for different categories
    visualize_error_modes(error_details, images, gt_by_img, pred_by_img, categories, output_dir, prompt_type)

    return {
        "prompt_type": prompt_type,
        "mean_box_iou": mean_box_iou,
        "mean_mask_iou": mean_mask_iou,
        "precision": precision,
        "recall": recall,
        "f1_score": f1_score,
        "semantic_miss": error_counts["semantic_miss"],
        "semantic_extra": error_counts["semantic_extra"],
        "localization_error": error_counts["localization"],
        "segmentation_error": error_counts["segmentation"],
        "success_count": error_counts["success"]
    }

def draw_annotations(draw_handle, annotations, categories, outline_color, width, height, is_pred=False):
    """Draw bounding boxes and masks on canvas."""
    for ann in annotations:
        bbox = ann['bbox']
        # COCO bbox: [x_min, y_min, width, height]
        x1, y1, w_b, h_b = bbox
        x2, y2 = x1 + w_b, y1 + h_b
        
        # Draw box
        draw_handle.rectangle([x1, y1, x2, y2], outline=outline_color, width=2)
        
        # Label
        cat_name = categories.get(ann['category_id'], "unknown")
        label = f"{cat_name}"
        if is_pred and 'score' in ann:
            label += f" {ann['score']:.2f}"
        draw_handle.text((x1 + 2, y1 + 2), label, fill=outline_color)
        
        # Draw transparent mask
        seg = ann.get('segmentation')
        if seg is not None:
            mask_np = decode_mask_if_needed(seg, height, width)
            # Create semi-transparent overlay
            overlay = Image.new('RGBA', (width, height), (0, 0, 0, 0))
            overlay_draw = ImageDraw.Draw(overlay)
            
            # Find contours or draw pixel by pixel
            mask_pixels = np.where(mask_np > 0)
            # Create RGBA color with alpha = 100
            color_val = outline_color
            if color_val == "green":
                rgba = (0, 255, 0, 100)
            elif color_val == "red":
                rgba = (255, 0, 0, 100)
            else:
                rgba = (0, 0, 255, 100)
                
            for py, px in zip(mask_pixels[0], mask_pixels[1]):
                overlay_draw.point((px, py), fill=rgba)
                
            return overlay # return overlay to paste it
    return None

def visualize_error_modes(error_details, images, gt_by_img, pred_by_img, categories, output_dir, prompt_type):
    """
    Save side-by-side visualization grids showing Ground Truth and predictions
    labeled with specific error types.
    """
    # Group details by error type
    grouped = {}
    for detail in error_details:
        err = detail['error_type']
        if err not in grouped:
            grouped[err] = []
        grouped[err].append(detail)
        
    for error_type, examples in grouped.items():
        if error_type == "success":
            continue # Focus on errors, but success can also be plotted
            
        # Select up to 3 examples
        examples_to_plot = examples[:3]
        for idx, ex in enumerate(examples_to_plot):
            img_id = ex['image_id']
            img_info = images[img_id]
            h, w = img_info['height'], img_info['width']
            
            # Create a blank image canvas if actual image is missing
            img_path = os.path.join('data', img_info.get('file_name', ''))
            if os.path.exists(img_path):
                img_gt = Image.open(img_path).convert('RGBA')
                img_pred = Image.open(img_path).convert('RGBA')
            else:
                # Generate a gray canvas if no real image is found
                img_gt = Image.new('RGBA', (w, h), (128, 128, 128, 255))
                img_pred = Image.new('RGBA', (w, h), (128, 128, 128, 255))
                
            draw_gt = ImageDraw.Draw(img_gt)
            draw_pred = ImageDraw.Draw(img_pred)
            
            # Draw GT annotations (Green)
            gt_anns = gt_by_img.get(img_id, [])
            overlay_gt = draw_annotations(draw_gt, gt_anns, categories, "green", w, h, is_pred=False)
            if overlay_gt:
                img_gt = Image.alpha_composite(img_gt, overlay_gt)
                
            # Draw predictions (Red)
            pred_anns = pred_by_img.get(img_id, [])
            overlay_pred = draw_annotations(draw_pred, pred_anns, categories, "red", w, h, is_pred=True)
            if overlay_pred:
                img_pred = Image.alpha_composite(img_pred, overlay_pred)
                
            # Plot using Matplotlib
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            axes[0].imshow(img_gt)
            axes[0].set_title(f"Ground Truth ({img_info.get('file_name', f'ID {img_id}')})")
            axes[0].axis('off')
            
            axes[1].imshow(img_pred)
            title = f"Prediction - Error: {error_type.upper()}"
            if ex['box_iou'] > 0:
                title += f"\nBox IoU: {ex['box_iou']:.2f} | Mask IoU: {ex['mask_iou']:.2f}"
            axes[1].set_title(title)
            axes[1].axis('off')
            
            plt.tight_layout()
            out_filename = f"{prompt_type}_{error_type}_ex{idx+1}.png"
            out_path = os.path.join(output_dir, 'error_analysis', out_filename)
            plt.savefig(out_path)
            plt.close()
            print(f"Saved error analysis plot: {out_path}")

def generate_mock_coco_data(output_dir):
    """
    Generate mock COCO ground truth and predictions JSON files 
    for validation, verification and unit testing.
    """
    print("\n--- Generating Mock COCO Dataset & Predictions ---")
    data_dir = os.path.join(output_dir, '..', 'data')
    os.makedirs(data_dir, exist_ok=True)
    
    gt_path = os.path.join(data_dir, 'mock_instances_val2017.json')
    
    # 1. Create Ground Truth
    gt_data = {
        "images": [
            {"id": 1, "width": 640, "height": 480, "file_name": "mock_dog_cat.jpg"},
            {"id": 2, "width": 640, "height": 480, "file_name": "mock_car.jpg"},
            {"id": 3, "width": 640, "height": 480, "file_name": "mock_person.jpg"}
        ],
        "categories": [
            {"id": 1, "name": "dog"},
            {"id": 2, "name": "cat"},
            {"id": 3, "name": "car"},
            {"id": 4, "name": "person"}
        ],
        "annotations": [
            # Image 1 (Dog and Cat)
            {
                "id": 101, "image_id": 1, "category_id": 1,
                "bbox": [100, 150, 200, 250], "area": 50000.0, "iscrowd": 0,
                # Polygon coordinates
                "segmentation": [[100, 150, 300, 150, 300, 400, 100, 400]]
            },
            {
                "id": 102, "image_id": 1, "category_id": 2,
                "bbox": [350, 200, 150, 150], "area": 22500.0, "iscrowd": 0,
                "segmentation": [[350, 200, 500, 200, 500, 350, 350, 350]]
            },
            # Image 2 (Car)
            {
                "id": 103, "image_id": 2, "category_id": 3,
                "bbox": [50, 100, 500, 300], "area": 150000.0, "iscrowd": 0,
                "segmentation": [[50, 100, 550, 100, 550, 400, 50, 400]]
            },
            # Image 3 (Person)
            {
                "id": 104, "image_id": 3, "category_id": 4,
                "bbox": [200, 50, 200, 380], "area": 76000.0, "iscrowd": 0,
                "segmentation": [[200, 50, 400, 50, 400, 430, 200, 430]]
            }
        ]
    }
    
    with open(gt_path, 'w') as f:
        json.dump(gt_data, f, indent=2)
    print(f"Generated mock ground truth at: {gt_path}")

    # Helper to build RLE or Polygon for prediction
    def get_square_rle(x, y, w, h, img_h=480, img_w=640):
        # Return a simple polygon segment
        return [[x, y, x + w, y, x + w, y + h, x, y + h]]

    # 2. Predictions - Simple Prompt (Good predictions)
    pred_simple = [
        # Image 1 (Accurate Dog, slightly shifted Cat)
        {
            "image_id": 1, "category_id": 1, "score": 0.95,
            "bbox": [102, 148, 196, 254],
            "segmentation": get_square_rle(102, 148, 196, 254)
        },
        {
            "image_id": 1, "category_id": 2, "score": 0.88,
            "bbox": [340, 210, 160, 140],
            "segmentation": get_square_rle(340, 210, 160, 140)
        },
        # Image 2 (Accurate Car)
        {
            "image_id": 2, "category_id": 3, "score": 0.97,
            "bbox": [55, 95, 490, 305],
            "segmentation": get_square_rle(55, 95, 490, 305)
        },
        # Image 3 (Accurate Person)
        {
            "image_id": 3, "category_id": 4, "score": 0.91,
            "bbox": [205, 48, 190, 384],
            "segmentation": get_square_rle(205, 48, 190, 384)
        }
    ]
    simple_pred_path = os.path.join(output_dir, 'predictions_simple.json')
    with open(simple_pred_path, 'w') as f:
        json.dump(pred_simple, f, indent=2)
    print(f"Generated mock predictions (simple) at: {simple_pred_path}")

    # 3. Predictions - Detailed Prompt (Excellent boxes, slightly better masks)
    pred_detailed = [
        {
            "image_id": 1, "category_id": 1, "score": 0.98,
            "bbox": [100, 150, 200, 250],
            "segmentation": get_square_rle(100, 150, 200, 250)
        },
        {
            "image_id": 1, "category_id": 2, "score": 0.92,
            "bbox": [350, 200, 150, 150],
            "segmentation": get_square_rle(350, 200, 150, 150)
        },
        {
            "image_id": 2, "category_id": 3, "score": 0.99,
            "bbox": [50, 100, 500, 300],
            "segmentation": get_square_rle(50, 100, 500, 300)
        },
        {
            "image_id": 3, "category_id": 4, "score": 0.96,
            "bbox": [200, 50, 200, 380],
            "segmentation": get_square_rle(200, 50, 200, 380)
        }
    ]
    detailed_pred_path = os.path.join(output_dir, 'predictions_detailed.json')
    with open(detailed_pred_path, 'w') as f:
        json.dump(pred_detailed, f, indent=2)
    print(f"Generated mock predictions (detailed) at: {detailed_pred_path}")

    # 4. Predictions - Ambiguous Prompt (Simulate multiple errors)
    # - Cat missed (Semantic Miss)
    # - Extra prediction (Semantic Extra)
    # - Car has localization error (shifted box)
    # - Person has segmentation error (poor mask overlap)
    pred_ambiguous = [
        # Image 1 (Dog detected, Cat missed, Extra Person predicted)
        {
            "image_id": 1, "category_id": 1, "score": 0.75,
            "bbox": [95, 155, 210, 240],
            "segmentation": get_square_rle(95, 155, 210, 240)
        },
        {
            "image_id": 1, "category_id": 4, "score": 0.65, # Semantic Extra
            "bbox": [450, 50, 100, 100],
            "segmentation": get_square_rle(450, 50, 100, 100)
        },
        # Image 2 (Car has Localization Error: shifted by 100 pixels)
        {
            "image_id": 2, "category_id": 3, "score": 0.58,
            "bbox": [150, 150, 480, 280],
            "segmentation": get_square_rle(150, 150, 480, 280)
        },
        # Image 3 (Person has Segmentation Error: box is fine, but mask only covers top half)
        {
            "image_id": 3, "category_id": 4, "score": 0.81,
            "bbox": [202, 52, 196, 376],
            "segmentation": get_square_rle(202, 52, 196, 180) # height is 180 instead of 376
        }
    ]
    ambiguous_pred_path = os.path.join(output_dir, 'predictions_ambiguous.json')
    with open(ambiguous_pred_path, 'w') as f:
        json.dump(pred_ambiguous, f, indent=2)
    print(f"Generated mock predictions (ambiguous) at: {ambiguous_pred_path}")

    return gt_path, {
        "simple": simple_pred_path,
        "detailed": detailed_pred_path,
        "ambiguous": ambiguous_pred_path
    }

def main():
    parser = argparse.ArgumentParser(description="COCO Evaluation and Error Analysis Framework")
    parser.add_argument('--gt_json', type=str, default='', help='Path to ground truth instances JSON file')
    parser.add_argument('--pred_dir', type=str, default='results', help='Directory containing predictions')
    parser.add_argument('--output_dir', type=str, default='results', help='Directory to save output files')
    parser.add_argument('--prompt_types', type=str, default='simple,detailed,ambiguous', 
                        help='Comma-separated list of prompt types to evaluate')
    parser.add_argument('--pred_file', type=str, default='', 
                        help='Path to a single prediction JSON file (bypasses prompt_types search)')
    parser.add_argument('--test_mock', action='store_true', help='Generate mock COCO dataset and run tests')
    
    args = parser.parse_args()

    # Create directory structure
    create_dirs(args.output_dir)

    if args.test_mock:
        print("\n=== Running end-to-end Test with Mock Data ===")
        gt_path, pred_paths = generate_mock_coco_data(args.output_dir)
        args.gt_json = gt_path
    else:
        if not args.gt_json or not os.path.exists(args.gt_json):
            parser.error("Must specify a valid --gt_json path or use --test_mock to run mock verification.")
        
        pred_paths = {}
        if args.pred_file:
            if os.path.exists(args.pred_file):
                # Use filename without extension as prompt type name
                basename = os.path.basename(args.pred_file)
                prompt_type_name = os.path.splitext(basename)[0]
                pred_paths[prompt_type_name] = args.pred_file
            else:
                parser.error(f"Specified prediction file does not exist: {args.pred_file}")
        else:
            prompt_list = [p.strip() for p in args.prompt_types.split(',')]
            for p in prompt_list:
                path = os.path.join(args.pred_dir, f"predictions_{p}.json")
                if os.path.exists(path):
                    pred_paths[p] = path
                else:
                    print(f"[WARNING] Prediction file for prompt '{p}' not found at: {path}")

    if not pred_paths:
        print("[ERROR] No prediction files found for evaluation.")
        return

    evaluation_summaries = []

    # Run evaluation and analysis for each prompt type
    for prompt_type, pred_path in pred_paths.items():
        print(f"\n==================================================")
        print(f"Evaluating Prompt Type: {prompt_type.upper()}")
        print(f"==================================================")
        
        # 1. Official COCO Evaluation (if pycocotools is available)
        coco_eval_bbox = run_coco_evaluation(args.gt_json, pred_path, 'bbox')
        coco_eval_segm = run_coco_evaluation(args.gt_json, pred_path, 'segm')
        
        # 2. Granular Custom Metrics & Error Analysis
        summary = analyze_errors_and_metrics(args.gt_json, pred_path, args.output_dir, prompt_type)
        
        # If official COCO metrics were calculated, append them to the summary
        if coco_eval_bbox and coco_eval_bbox.stats is not None and len(coco_eval_bbox.stats) > 0:
            summary['coco_bbox_ap'] = coco_eval_bbox.stats[0] # AP @[ IoU=0.50:0.95 ]
            summary['coco_bbox_ap50'] = coco_eval_bbox.stats[1] # AP @[ IoU=0.50 ]
        else:
            summary['coco_bbox_ap'] = -1.0
            summary['coco_bbox_ap50'] = -1.0
            
        if coco_eval_segm and coco_eval_segm.stats is not None and len(coco_eval_segm.stats) > 0:
            summary['coco_mask_ap'] = coco_eval_segm.stats[0] # AP @[ IoU=0.50:0.95 ]
            summary['coco_mask_ap50'] = coco_eval_segm.stats[1] # AP @[ IoU=0.50 ]
        else:
            summary['coco_mask_ap'] = -1.0
            summary['coco_mask_ap50'] = -1.0

        evaluation_summaries.append(summary)

    # 3. Save Overall Cross-Prompt Comparison Log
    comparison_csv = os.path.join(args.output_dir, 'logs', 'overall_comparison.csv')
    with open(comparison_csv, 'w', newline='') as f:
        fieldnames = [
            'prompt_type', 'mean_box_iou', 'mean_mask_iou', 'precision', 'recall', 'f1_score',
            'coco_bbox_ap', 'coco_bbox_ap50', 'coco_mask_ap', 'coco_mask_ap50',
            'semantic_miss', 'semantic_extra', 'localization_error', 'segmentation_error', 'success_count'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for summary in evaluation_summaries:
            formatted_row = {k: (f"{v:.4f}" if isinstance(v, float) and v >= 0 else v) for k, v in summary.items()}
            writer.writerow(formatted_row)
            
    print(f"\n==================================================")
    print(f"Overall Evaluation Summary comparison saved to: {comparison_csv}")
    print(f"==================================================")

if __name__ == '__main__':
    main()
