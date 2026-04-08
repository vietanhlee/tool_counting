# Công Cụ Đếm Xe (PyQt + SQLite)

Ứng dụng desktop giúp đếm xe trong ảnh với YOLO, có giao diện để kiểm tra và chỉnh sửa thủ công.

## Chức năng chính

- Chọn thư mục chứa ảnh
- Chọn model YOLO (khuyến nghị dùng `model.pt`, quy ước class cố định: `0 = car`, `1 = motorcycle`)
- Tự động nhận diện và gán nhãn tất cả ảnh
- Hiển thị bounding box hoặc tâm bbox để review
- Cho phép sửa lại số lượng xe thủ công
- Lưu tiến độ theo từng ảnh vào SQLite
- Xuất kết quả cuối cùng ra JSON
- Chuyển file JSON kết quả sang CSV bằng script riêng

## Công nghệ sử dụng

- Python 3.10+
- PyQt5
- SQLite3 (có sẵn trong Python)
- Ultralytics YOLO
- OpenCV
- Pandas (để chuyển JSON sang CSV)

## Cài đặt

```bash
pip install -r requirements.txt
```

## Chạy ứng dụng đếm xe

```bash
python app.py
```

## Quy trình sử dụng nhanh

1. Chọn thư mục ảnh trước bằng nút `Browse Image Folder`.
2. Chọn model sau bằng nút `Browse Model` và chọn đúng file `model.pt`.
3. (Tùy chọn) Điều chỉnh `Confidence` nếu cần.
4. Bấm `Auto Label` để chạy nhận diện.
5. Kiểm tra kết quả, chỉnh lại số lượng nếu cần rồi bấm `Save Current` để lưu và chuyển ảnh tiếp theo.

## Định dạng JSON đầu ra

Mỗi phần tử có dạng:

```json
{
  "image_name": "xxx.jpg",
  "motorcycle_count": 3,
  "car_count": 1
}
```

## Chuyển JSON sang CSV

Script: `json_to_csv.py`

Chạy với đường dẫn mặc định:

```bash
python json_to_csv.py
```

Lệnh trên sẽ đọc `vehicle_counts.json` và tạo `vehicle_counts.csv` trong cùng thư mục.

Chạy với file tùy chỉnh:

```bash
python json_to_csv.py duong_dan_input.json duong_dan_output.csv
```

## Lưu ý

- Mapping class được cố định trong app:
  - `0`: car
  - `1`: motorcycle
- Sau khi auto-label, bạn nên review lại và bấm Save Current để đánh dấu ảnh đã chốt số liệu.
