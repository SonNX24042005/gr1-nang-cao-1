import os
import zipfile
import urllib.request
import json
import argparse

def download_file(url, output_path):
    """Download a file with a progress bar indicator."""
    print(f"Downloading {url}...")
    def report_hook(block_num, block_size, total_size):
        read_so_far = block_num * block_size
        if total_size > 0:
            percent = read_so_far * 1e2 / total_size
            print(f"\rProgress: {percent:.1f}% ({read_so_far / (1024*1024):.2f} MB / {total_size / (1024*1024):.2f} MB)", end="")
        else:
            print(f"\rDownloaded {read_so_far / (1024*1024):.2f} MB", end="")
    
    urllib.request.urlretrieve(url, output_path, report_hook)
    print("\nDownload completed!")

def setup_mini_coco(output_dir, num_images):
    """
    Download COCO 2017 validation annotations, extract a small subset (e.g., 20 images),
    and download only those specific images from the COCO CDN.
    """
    # Create directories
    data_dir = os.path.join(output_dir, 'data')
    anno_dir = os.path.join(data_dir, 'annotations')
    img_dir = os.path.join(data_dir, 'val2017')
    
    os.makedirs(anno_dir, exist_ok=True)
    os.makedirs(img_dir, exist_ok=True)
    
    # 1. Download Annotations zip if not already present
    ann_zip_path = os.path.join(data_dir, 'annotations_trainval2017.zip')
    ann_url = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
    
    val_json_name = 'instances_val2017.json'
    extracted_val_json = os.path.join(anno_dir, val_json_name)
    
    if not os.path.exists(extracted_val_json):
        if not os.path.exists(ann_zip_path):
            download_file(ann_url, ann_zip_path)
            
        print("Extracting instances_val2017.json...")
        with zipfile.ZipFile(ann_zip_path, 'r') as zip_ref:
            # This will extract f'annotations/{val_json_name}' inside data_dir
            # yielding: data/annotations/instances_val2017.json
            zip_ref.extract(f'annotations/{val_json_name}', data_dir)
            
        # Optional: remove the zip file to save space
        try:
            os.remove(ann_zip_path)
            print("Cleaned up annotations zip file.")
        except Exception:
            pass

    # 2. Read annotations to select the subset
    print(f"Reading COCO annotations from {extracted_val_json}...")
    with open(extracted_val_json, 'r') as f:
        coco_data = json.load(f)
        
    # Select the first N images
    selected_images = coco_data['images'][:num_images]
    selected_image_ids = {img['id'] for img in selected_images}
    
    # Filter annotations to keep only those belonging to selected images
    selected_annotations = [
        ann for ann in coco_data['annotations'] if ann['image_id'] in selected_image_ids
    ]
    
    # Save the mini annotation JSON
    mini_json_path = os.path.join(anno_dir, f'mini_instances_val2017.json')
    mini_coco_data = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "images": selected_images,
        "annotations": selected_annotations,
        "categories": coco_data['categories']
    }
    
    with open(mini_json_path, 'w') as f:
        json.dump(mini_coco_data, f, indent=2)
    print(f"Saved mini annotation JSON with {len(selected_images)} images to: {mini_json_path}")
    
    # 3. Download the specific images from COCO CDN
    print(f"\nDownloading {len(selected_images)} images from COCO CDN...")
    for idx, img in enumerate(selected_images):
        file_name = img['file_name']
        img_url = f"http://images.cocodataset.org/val2017/{file_name}"
        img_out_path = os.path.join(img_dir, file_name)
        
        if os.path.exists(img_out_path):
            print(f"[{idx+1}/{num_images}] Image already exists: {file_name}")
            continue
            
        print(f"[{idx+1}/{num_images}] Downloading image: {file_name}")
        try:
            urllib.request.urlretrieve(img_url, img_out_path)
        except Exception as e:
            print(f"Failed to download image {file_name}: {e}")
            
    print(f"\nSuccessfully set up mini COCO dataset in: {data_dir}")
    print(f"  Annotations: {mini_json_path}")
    print(f"  Images folder: {img_dir}")

def main():
    parser = argparse.ArgumentParser(description="Download a mini COCO validation subset (images and annotations)")
    parser.add_argument('--output_dir', type=str, default='.', help='Project root directory')
    parser.add_argument('--num_images', type=int, default=15, help='Number of images to download')
    args = parser.parse_args()
    
    setup_mini_coco(args.output_dir, args.num_images)

if __name__ == '__main__':
    main()
