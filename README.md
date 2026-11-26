# 🚦 Traffic Vehicle Counter

Counts vehicles crossing a line in a traffic video using **YOLOv8 object tracking** and **OpenCV**. Each vehicle gets a tracking ID, so it is counted once, split by direction (IN / OUT) and type (car, motorcycle, bus, truck, bicycle).

## Features

- YOLOv8 detection + ByteTrack tracking (each vehicle keeps its own ID)
- Configurable counting line anywhere in the frame
- Counts per direction and per vehicle type, with no double counting
- Live overlay with boxes, IDs and running totals
- Saves an annotated video plus a report:
  - `crossings.csv`: every crossing with frame number, ID, type and direction
  - `summary.json`: totals by type and direction
- Works on video files and webcams

## Setup

```bash
pip install -r requirements.txt
```

The `yolov8n.pt` model downloads automatically on the first run.

## Usage

```bash
# default line across the frame at 55% height
python traffic_counter.py --source traffic.mp4

# custom line (fractions of width/height) and save the annotated video
python traffic_counter.py --source traffic.mp4 --line 0 0.6 1 0.6 --output counted.mp4
```

Example output:

```
Frames processed: 1800
Vehicles IN: 42  OUT: 37
  bus         in=3    out=2    total=5
  car         in=31   out=29   total=60
  motorcycle  in=8    out=6    total=14
Report saved to report/
```

*(numbers depend on your video)*

## How it works

1. YOLOv8 detects vehicles in each frame, and ByteTrack links detections across frames into tracks.
2. For each track, the centre of its box is tested against the counting line with a cross product to see which side it is on.
3. When a track's side flips, it has crossed: it's counted once in that direction and never again.

The crossing logic lives in `line_counter.py` and has no YOLO dependency, so it is unit tested on its own.

## Run tests

```bash
python -m unittest -v
```

## Options

| Flag | Default | Description |
|---|---|---|
| `--source` | required | Video path or webcam index |
| `--line X1 Y1 X2 Y2` | `0 0.55 1 0.55` | Counting line as fractions of the frame |
| `--model` | `yolov8n.pt` | YOLOv8 weights |
| `--conf` | `0.35` | Detection confidence |
| `--output` | none | Save annotated video |
| `--report-dir` | `report` | Where CSV/JSON reports go |
| `--no-show` | off | Run without a preview window |

## Tech

Python, Ultralytics YOLOv8, ByteTrack, OpenCV
