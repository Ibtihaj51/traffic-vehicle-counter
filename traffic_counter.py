"""Count vehicles crossing a line in a traffic video using YOLOv8 tracking.

Examples:
    python traffic_counter.py --source traffic.mp4
    python traffic_counter.py --source traffic.mp4 --line 0 0.6 1 0.6 --output counted.mp4
    python traffic_counter.py --source 0          # webcam
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
from ultralytics import YOLO

from line_counter import LineCounter

VEHICLES = {"car", "motorcycle", "bus", "truck", "bicycle"}
COLORS = {"car": (0, 200, 0), "motorcycle": (255, 140, 0), "bus": (0, 140, 255),
          "truck": (200, 0, 200), "bicycle": (255, 255, 0)}


def draw_overlay(frame, counter: LineCounter, a, b):
    cv2.line(frame, a, b, (0, 0, 255), 3)
    rows = [f"IN: {counter.total('in')}   OUT: {counter.total('out')}"]
    rows += [f"{k}: {v['total']}" for k, v in counter.summary().items()]
    cv2.rectangle(frame, (0, 0), (260, 26 * len(rows) + 10), (0, 0, 0), -1)
    for i, text in enumerate(rows):
        cv2.putText(frame, text, (10, 26 * (i + 1)), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)


def save_report(counter: LineCounter, out_dir: Path, source: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "crossings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["frame", "track_id", "label", "direction"])
        writer.writeheader()
        writer.writerows(counter.events)
    report = {"source": str(source), "total_in": counter.total("in"),
              "total_out": counter.total("out"), "by_type": counter.summary()}
    (out_dir / "summary.json").write_text(json.dumps(report, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description="Count vehicles crossing a line with YOLOv8.")
    p.add_argument("--source", required=True, help="video file or webcam index")
    p.add_argument("--model", default="yolov8n.pt")
    p.add_argument("--conf", type=float, default=0.35)
    p.add_argument("--line", type=float, nargs=4, metavar=("X1", "Y1", "X2", "Y2"),
                   default=[0, 0.55, 1, 0.55], help="counting line as fractions of width/height")
    p.add_argument("--output", help="save annotated video here (.mp4)")
    p.add_argument("--report-dir", default="report", help="folder for crossings.csv and summary.json")
    p.add_argument("--no-show", action="store_true")
    args = p.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open {args.source}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    a = (int(args.line[0] * w), int(args.line[1] * h))
    b = (int(args.line[2] * w), int(args.line[3] * h))
    counter = LineCounter(a, b)
    model = YOLO(args.model)
    vehicle_ids = [i for i, n in model.names.items() if n in VEHICLES]
    writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h)) if args.output else None

    frame_no = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame_no += 1
        result = model.track(frame, persist=True, conf=args.conf, classes=vehicle_ids, verbose=False)[0]

        if result.boxes.id is not None:
            for box, tid, cls in zip(result.boxes.xyxy.tolist(), result.boxes.id.int().tolist(),
                                     result.boxes.cls.int().tolist()):
                label = model.names[cls]
                x1, y1, x2, y2 = map(int, box)
                center = ((x1 + x2) / 2, (y1 + y2) / 2)
                counter.update(tid, label, center, frame_no)
                color = COLORS.get(label, (0, 255, 0))
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                cv2.putText(frame, f"{label} #{tid}", (x1, max(y1 - 6, 12)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                cv2.circle(frame, (int(center[0]), int(center[1])), 3, color, -1)

        draw_overlay(frame, counter, a, b)
        if writer:
            writer.write(frame)
        if not args.no_show:
            cv2.imshow("Traffic Vehicle Counter (q to quit)", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    report = save_report(counter, Path(args.report_dir), args.source)
    print(f"Frames processed: {frame_no}")
    print(f"Vehicles IN: {report['total_in']}  OUT: {report['total_out']}")
    for label, c in report["by_type"].items():
        print(f"  {label:<11} in={c['in']:<4} out={c['out']:<4} total={c['total']}")
    print(f"Report saved to {args.report_dir}/")


if __name__ == "__main__":
    main()
