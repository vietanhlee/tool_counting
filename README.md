# Vehicle Counting Tool (PyQt + SQLite)

Desktop app to:

- Select a YOLO model (`0 = car`, `1 = motorcycle`)
- Select an image folder
- Auto-label all images with YOLO
- Show bounding boxes for review
- Let user correct final vehicle counts manually
- Save progress to SQLite
- Export final counts to JSON

## Tech Stack

- Python 3.10+
- PyQt5
- SQLite3 (built-in)
- Ultralytics YOLO
- OpenCV

## Install

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py
```

## Output JSON format

Each item:

```json
{
  "image_name": "xxx.jpg",
  "motorcycle_count": 3,
  "car_count": 1
}
```

## Notes

- Model class mapping is fixed as requested:
  - `0`: car
  - `1`: motorcycle
- Auto-label shows boxes and class labels directly on the image.
- User can adjust final counts when YOLO misses vehicles.
