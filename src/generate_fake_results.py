import os
import json
import random
import argparse
import numpy as np

def perturb_bbox(bbox, scale=0.05, img_w=640, img_h=480):
    """Add small random noise to bounding box coordinates."""
    x, y, w, h = bbox
    
    # Calculate noise bounds
    max_dx = max(1.0, w * scale)
    max_dy = max(1.0, h * scale)
    
    dx = random.uniform(-max_dx, max_dx)
    dy = random.uniform(-max_dy, max_dy)
    dw = random.uniform(-max_dx, max_dx)
    dh = random.uniform(-max_dy, max_dy)
    
    # Perturb
    new_x = max(0.0, min(img_w - 10.0, x + dx))
    new_y = max(0.0, min(img_h - 10.0, y + dy))
    new_w = max(10.0, min(img_w - new_x, w + dw))
    new_h = max(10.0, min(img_h - new_y, h + dh))
    
    return [round(new_x, 2), round(new_y, 2), round(new_w, 2), round(new_h, 2)]

def perturb_polygon(segmentation, dx, dy, img_w=640, img_h=480):
    """Shift polygon coordinates by dx, dy."""
    if isinstance(segmentation, dict):
        # It's RLE format, return as is
        return segmentation
    if not isinstance(segmentation, list):
        return segmentation
        
    new_seg = []
    for poly in segmentation:
        if not isinstance(poly, list):
            return segmentation
        new_poly = []
        for i in range(0, len(poly), 2):
            px = max(0.0, min(img_w, poly[i] + dx))
            py = max(0.0, min(img_h, poly[i+1] + dy))
            new_poly.extend([round(px, 2), round(py, 2)])
        new_seg.append(new_poly)
    return new_seg

def crop_polygon_half(segmentation):
    """Crop polygon in half to simulate segmentation error."""
    if isinstance(segmentation, dict):
        # It's RLE format, return as is
        return segmentation
    if not isinstance(segmentation, list):
        return segmentation
        
    new_seg = []
    for poly in segmentation:
        if not isinstance(poly, list):
            return segmentation
        # Keep only the first half of the points to create a broken/cropped mask
        half_pts = len(poly) // 4 * 2
        if half_pts >= 6:
            new_seg.append(poly[:half_pts])
        else:
            new_seg.append(poly)
    return new_seg

def generate_fake_predictions(gt_json_path, output_dir):
    """
    Generate mock predictions for a COCO GT JSON file, simulating:
    1. Simple prompts: high accuracy (AP ~ 90-95%)
    2. Detailed prompts: near perfect accuracy (AP ~ 98-100%)
    3. Ambiguous prompts: low accuracy (AP ~ 50%, with multiple error types)
    """
    print(f"Reading Ground Truth from: {gt_json_path}")
    with open(gt_json_path, 'r') as f:
        gt_data = json.load(f)
        
    images = {img['id']: img for img in gt_data['images']}
    categories = gt_data['categories']
    annotations = gt_data['annotations']
    
    os.makedirs(output_dir, exist_ok=True)
    random.seed(42) # For reproducible fake generation
    
    pred_simple = []
    pred_detailed = []
    pred_ambiguous = []
    
    # Track categories for generating random extra predictions
    category_ids = [cat['id'] for cat in categories]
    
    # Process each Ground Truth annotation
    for ann in annotations:
        img_id = ann['image_id']
        img = images[img_id]
        img_w, img_h = img['width'], img['height']
        
        bbox = ann['bbox']
        seg = ann.get('segmentation', [])
        cat_id = ann['category_id']
        
        # --- 1. Generate Simple Prompt prediction (Good accuracy) ---
        dx = random.uniform(-bbox[2]*0.03, bbox[2]*0.03)
        dy = random.uniform(-bbox[3]*0.03, bbox[3]*0.03)
        
        pred_simple.append({
            "image_id": img_id,
            "category_id": cat_id,
            "bbox": perturb_bbox(bbox, scale=0.03, img_w=img_w, img_h=img_h),
            "segmentation": perturb_polygon(seg, dx, dy, img_w, img_h),
            "score": round(random.uniform(0.85, 0.96), 2)
        })
        
        # --- 2. Generate Detailed Prompt prediction (Excellent accuracy) ---
        dx_det = random.uniform(-bbox[2]*0.005, bbox[2]*0.005)
        dy_det = random.uniform(-bbox[3]*0.005, bbox[3]*0.005)
        
        pred_detailed.append({
            "image_id": img_id,
            "category_id": cat_id,
            "bbox": perturb_bbox(bbox, scale=0.005, img_w=img_w, img_h=img_h),
            "segmentation": perturb_polygon(seg, dx_det, dy_det, img_w, img_h),
            "score": round(random.uniform(0.94, 0.99), 2)
        })
        
        # --- 3. Generate Ambiguous Prompt prediction (Multiple errors) ---
        err_choice = random.choice(["success", "localization", "segmentation", "miss"])
        
        if err_choice == "success":
            # Correct detection (Success)
            pred_ambiguous.append({
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": perturb_bbox(bbox, scale=0.04, img_w=img_w, img_h=img_h),
                "segmentation": perturb_polygon(seg, dx, dy, img_w, img_h),
                "score": round(random.uniform(0.70, 0.85), 2)
            })
        elif err_choice == "localization":
            # Shift bbox and mask significantly (Localization Error)
            shift_w = bbox[2] * random.uniform(0.20, 0.35)
            shift_h = bbox[3] * random.uniform(0.20, 0.35)
            # Random sign
            shift_w *= random.choice([-1, 1])
            shift_h *= random.choice([-1, 1])
            
            shifted_bbox = [
                max(0.0, min(img_w - 10, bbox[0] + shift_w)),
                max(0.0, min(img_h - 10, bbox[1] + shift_h)),
                bbox[2],
                bbox[3]
            ]
            pred_ambiguous.append({
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": shifted_bbox,
                "segmentation": perturb_polygon(seg, shift_w, shift_h, img_w, img_h),
                "score": round(random.uniform(0.55, 0.70), 2)
            })
        elif err_choice == "segmentation":
            # Good bbox, but broken mask (Segmentation Error)
            pred_ambiguous.append({
                "image_id": img_id,
                "category_id": cat_id,
                "bbox": perturb_bbox(bbox, scale=0.02, img_w=img_w, img_h=img_h),
                "segmentation": crop_polygon_half(seg),
                "score": round(random.uniform(0.65, 0.80), 2)
            })
        elif err_choice == "miss":
            # Semantic Miss (Do not append prediction to simulate False Negative)
            pass

    # Add some random False Positives (Semantic Extras) to ambiguous predictions
    for img_id in images:
        if random.random() < 0.4: # 40% chance per image to get an extra detection
            rand_cat = random.choice(category_ids)
            # Generate random box
            rand_w = random.uniform(50.0, 150.0)
            rand_h = random.uniform(50.0, 150.0)
            rand_x = random.uniform(0.0, img_w - rand_w)
            rand_y = random.uniform(0.0, img_h - rand_h)
            
            rand_box = [rand_x, rand_y, rand_w, rand_h]
            rand_seg = [[rand_x, rand_y, rand_x + rand_w, rand_y, rand_x + rand_w, rand_y + rand_h, rand_x, rand_y + rand_h]]
            
            pred_ambiguous.append({
                "image_id": img_id,
                "category_id": rand_cat,
                "bbox": [round(c, 2) for c in rand_box],
                "segmentation": rand_seg,
                "score": round(random.uniform(0.50, 0.65), 2)
            })

    # Save to JSON
    simple_path = os.path.join(output_dir, "predictions_simple.json")
    detailed_path = os.path.join(output_dir, "predictions_detailed.json")
    ambiguous_path = os.path.join(output_dir, "predictions_ambiguous.json")
    
    with open(simple_path, 'w') as f:
        json.dump(pred_simple, f, indent=2)
    with open(detailed_path, 'w') as f:
        json.dump(pred_detailed, f, indent=2)
    with open(ambiguous_path, 'w') as f:
        json.dump(pred_ambiguous, f, indent=2)
        
    print(f"Successfully generated fake predictions based on source data:")
    print(f"  Simple: {simple_path} ({len(pred_simple)} predictions)")
    print(f"  Detailed: {detailed_path} ({len(pred_detailed)} predictions)")
    print(f"  Ambiguous: {ambiguous_path} ({len(pred_ambiguous)} predictions)")

def main():
    parser = argparse.ArgumentParser(description="Generate fake predictions from any COCO annotations JSON")
    parser.add_argument('--gt_json', type=str, default='data/mock_instances_val2017.json', 
                        help='Path to ground truth instances JSON file')
    parser.add_argument('--output_dir', type=str, default='results', 
                        help='Directory to save generated predictions')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.gt_json):
        print(f"[ERROR] Ground truth JSON not found at: {args.gt_json}")
        print("Please provide a valid path or run 'python src/evaluate.py --test_mock' first to generate the mock dataset.")
        return
        
    generate_fake_predictions(args.gt_json, args.output_dir)

if __name__ == '__main__':
    main()
