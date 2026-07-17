# Hướng dẫn sử dụng Module Đánh giá và Phân tích Lỗi (COCO Evaluation)

Tài liệu này hướng dẫn cách thiết lập dữ liệu, cấu trúc định dạng kết quả đầu ra/đầu vào và cách chạy module đánh giá (`evaluate.py`) cho hệ thống phát hiện và phân đoạn đối tượng (Grounded-SAM).

---

## 1. Cấu trúc thư mục dự án

Chương trình hoạt động dựa trên cấu trúc thư mục sau:
```text
PRJ_FINAL/
├── data/
│   ├── annotations/
│   │   └── mini_instances_val2017.json   # Nhãn Ground Truth COCO
│   └── val2017/                          # Ảnh thật tương ứng
├── results/
│   ├── predictions_simple.json           # File kết quả từ pipeline (Prompt đơn giản)
│   ├── predictions_detailed.json         # File kết quả từ pipeline (Prompt chi tiết)
│   ├── predictions_ambiguous.json        # File kết quả từ pipeline (Prompt mơ hồ)
│   ├── logs/
│   │   └── overall_comparison.csv        # Bảng so sánh các chỉ số AP, AR, IoU
│   └── error_analysis/                   # Hình ảnh trực quan hóa các lỗi
├── src/
│   ├── evaluate.py                       # Code đánh giá chính
│   ├── generate_fake_results.py          # Sinh dữ liệu giả lập để test
│   └── download_mini_coco.py             # Tự động tải dữ liệu COCO mini
└── README.md                             # Hướng dẫn này
```

---

## 2. Giao ước dữ liệu đầu vào và Cách lưu trữ (Contract)

Để chương trình `evaluate.py` hoạt động chính xác, dữ liệu nhãn gốc (Ground Truth) và kết quả dự đoán từ mô hình (Predictions) cần tuân thủ cấu trúc sau:

### 2.1. Thiết lập và lưu trữ dữ liệu Ground Truth (Nhãn thực tế)

File nhãn Ground Truth phải tuân theo cấu trúc JSON chuẩn COCO (COCO Object Detection / Segmentation Task):
1. **Định dạng file JSON**: Chứa 3 trường thông tin chính:
   * `"images"`: Danh sách thông tin ảnh, bắt buộc phải có `"id"`, `"file_name"`, `"width"`, `"height"`.
     * Ví dụ: `{"id": 1, "file_name": "mock_dog.jpg", "width": 640, "height": 480}`
   * `"categories"`: Định nghĩa các lớp đối tượng, gồm `"id"` và `"name"`.
     * Ví dụ: `{"id": 1, "name": "dog"}`
   * `"annotations"`: Chứa nhãn thực tế của đối tượng, gồm `"image_id"`, `"category_id"`, `"bbox"` và `"segmentation"`.
     * Ví dụ: `{"image_id": 1, "category_id": 1, "bbox": [100, 150, 200, 250], "segmentation": [[100, 150, 300, 150, 300, 400, 100, 400]], "iscrowd": 0}`

2. **Cách tổ chức file**:
   * Lưu file nhãn JSON Ground Truth tại: `data/annotations/instances_val2017.json` (hoặc đường dẫn tùy chọn và truyền qua tham số `--gt_json`).
   * **Lưu trữ ảnh gốc**: Toàn bộ file ảnh gốc tương ứng (ví dụ: `mock_dog.jpg`) phải được đặt trong thư mục `data/` (hoặc thư mục chỉ định qua `--image_dir`). Tên của các file ảnh này **phải trùng khớp hoàn toàn** với thuộc tính `"file_name"` định nghĩa trong file JSON Ground Truth.

---

### 2.2. Giao ước & Cách lưu file kết quả dự đoán (Từ Pipeline của nhóm)

Thành viên chạy pipeline dự đoán cần xuất ra các file JSON dự đoán (ví dụ: `predictions_simple.json`, `predictions_detailed.json` hoặc một file dự đoán đơn lẻ) tuân theo định dạng chuẩn kết quả COCO:

1. **Cấu trúc JSON dự đoán**: Là một danh sách (List) các Dictionary, mỗi phần tử đại diện cho một đối tượng phát hiện được:
   ```json
   {
     "image_id": 1,                         // ID của ảnh (Trùng khớp với image_id trong Ground Truth)
     "category_id": 1,                      // ID của phân lớp (Trùng khớp với category_id trong Ground Truth)
     "bbox": [xmin, ymin, width, height],   // Tọa độ bounding box (tính bằng pixel, không chuẩn hóa)
     "segmentation": RLE_hoac_Polygon,      // Mask phân đoạn của đối tượng
     "score": 0.95                          // Độ tin cậy dự đoán (Số thực từ 0.0 đến 1.0)
   }
   ```

2. **Lưu ý về định dạng Mask (`segmentation`)**:
   * **Dạng Polygon**: Là danh sách tọa độ đa giác liên tục `[[x1, y1, x2, y2, ...]]`.
   * **Dạng RLE (Khuyến nghị cho SAM)**: Vì SAM xuất ra mặt nạ nhị phân (binary mask), ta nên nén sang RLE (Run-Length Encoding) để tối ưu dung lượng và tốc độ tính toán.

3. **Đoạn code Python mẫu để lưu kết quả trong `pipeline.py`**:
   Sử dụng đoạn code mẫu dưới đây để lưu kết quả dự đoán đúng chuẩn vào file JSON:

   ```python
   import json
   import numpy as np
   import pycocotools.mask as mask_utils

   def save_pipeline_predictions(predicted_objects, output_json_path):
       """
       predicted_objects: Danh sách các dict, mỗi dict chứa:
           - 'image_id': int
           - 'category_id': int
           - 'bbox': [xmin, ymin, w, h] (dạng pixel)
           - 'binary_mask': numpy array kích thước (H, W) chứa 0 và 1 (mask của SAM)
           - 'score': float (độ tin cậy)
       """
       coco_results = []
       
       for obj in predicted_objects:
           # 1. Mã hóa binary mask thành RLE chuẩn COCO
           # Yêu cầu mảng numpy ở dạng Fortran-contiguous
           fortran_mask = np.asfortranarray(obj['binary_mask'].astype(np.uint8))
           rle = mask_utils.encode(fortran_mask)
           
           # 2. Giải mã byte string 'counts' sang UTF-8 để lưu được vào JSON
           rle['counts'] = rle['counts'].decode('utf-8')
           
           # 3. Gom kết quả
           coco_results.append({
               "image_id": int(obj['image_id']),
               "category_id": int(obj['category_id']),
               "bbox": [round(float(c), 2) for c in obj['bbox']],
               "segmentation": rle,  # Lưu RLE nén trực tiếp vào đây
               "score": round(float(obj['score']), 4)
           })
           
       # 4. Ghi file JSON dự đoán
       with open(output_json_path, 'w') as f:
           json.dump(coco_results, f, indent=2)
       print(f"Đã lưu kết quả dự đoán đúng chuẩn tại: {output_json_path}")
   ```

---

## 3. Cài đặt môi trường

Chương trình yêu cầu các thư viện tiêu chuẩn như `numpy`, `matplotlib`, `pillow` và bộ thư viện chính thức `pycocotools`.

Cài đặt nhanh qua `pip`:
```powershell
pip install numpy matplotlib pillow pycocotools
```
*Lưu ý*: Nếu gặp lỗi biên dịch `pycocotools` trên Windows, chương trình có tích hợp sẵn cơ chế **tự tính toán IoU thuần (Pure-Python Fallback)** để tránh crash và vẫn xuất ra các báo cáo lỗi trực quan.

---

## 4. Cách chạy chương trình

### Bước A: Chuẩn bị dữ liệu COCO mẫu (Tự động tải 15 ảnh thực tế)
Nếu chưa tải toàn bộ tập dữ liệu COCO, bạn có thể tự động tải nhanh 15 ảnh và nhãn Ground Truth tương ứng để test:
```powershell
python src/download_mini_coco.py --num_images 15
```

### Bước B: Tạo kết quả dự đoán giả lập để kiểm thử
Sinh các file kết quả giả lập (Simple, Detailed, Ambiguous) từ dữ liệu 15 ảnh thật để chạy thử:
```powershell
python src/generate_fake_results.py --gt_json data/annotations/mini_instances_val2017.json --output_dir results
```

### Bước C: Chạy đánh giá

#### Trường hợp 1: Đánh giá một file kết quả đơn lẻ
Nếu bạn muốn đánh giá một file JSON dự đoán duy nhất (ví dụ: `pipeline_output.json`):
```powershell
python src/evaluate.py --gt_json data/annotations/mini_instances_val2017.json --pred_file results/predictions_simple.json
```

#### Trường hợp 2: Đánh giá so sánh chéo nhiều loại prompt
Nếu bạn muốn chạy so sánh chéo cả 3 loại file dự đoán (`predictions_simple.json`, `predictions_detailed.json`, `predictions_ambiguous.json`):
```powershell
python src/evaluate.py --gt_json data/annotations/mini_instances_val2017.json --pred_dir results --output_dir results
```

---

## 5. Kết quả đầu ra

Sau khi chạy xong, kết quả đánh giá sẽ được ghi nhận tại:
1. `results/logs/overall_comparison.csv`: Bảng so sánh các chỉ số độ chính xác (AP, AR, mIoU) và tổng số lượng các loại lỗi.
2. `results/error_analysis/`: Chứa các ảnh vẽ so sánh trực quan lỗi **Ground Truth vs. Predictions** đè trực tiếp lên ảnh gốc, ghi rõ loại lỗi:
   * **Localization Error**: Phát hiện được đối tượng nhưng khung Bounding Box bị lệch ($0.1 \le \text{IoU} < 0.5$).
   * **Segmentation Error**: Bounding Box chuẩn xác ($\text{IoU} \ge 0.5$) nhưng Mask phân đoạn bị lem hoặc thiếu hụt ($\text{Mask IoU} < 0.5$).
   * **Semantic Miss**: Bỏ sót hoàn toàn đối tượng Ground Truth.
   * **Semantic Extra**: Dự đoán dư thừa đối tượng không có trong nhãn Ground Truth.
