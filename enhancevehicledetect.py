import cv2
import time
import torch
import json
from datetime import datetime
from ultralytics import YOLO

# -------------------------
# Config
# -------------------------
MODEL_NAME = "yolov8n.pt"
IMGSZ = 480
DISPLAY_W, DISPLAY_H = 960, 540
CONF_THRES = 0.5

REAL_HEIGHTS = {
    "car": 1.5,
    "motorcycle": 1.2,
    "bus": 3.2,
    "truck": 3.0
}

SAFE_DIST = {
    "car": 10,
    "motorcycle": 8,
    "bus": 20,
    "truck": 25
}

FOCAL_LENGTH = 900

# -------------------------
# Model setup
# -------------------------
model = YOLO(MODEL_NAME)
use_cuda = torch.cuda.is_available()

if use_cuda:
    model.to("cuda")

label_map = {
    "car": "car",
    "motorcycle": "motorcycle",
    "bus": "bus",
    "truck": "truck"
}

vehicle_class_ids = [i for i, n in model.names.items() if n.lower() in label_map]

# -------------------------
# IOU Tracker
# -------------------------
class Track:
    def __init__(self, tid, xyxy):
        self.id = tid
        self.xyxy = xyxy
        self.last_seen = 0

def iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    inter_x1, inter_y1 = max(ax1, bx1), max(ay1, by1)
    inter_x2, inter_y2 = min(ax2, bx2), min(ay2, by2)

    iw, ih = max(0, inter_x2 - inter_x1), max(0, inter_y2 - inter_y1)
    inter = iw * ih

    if inter == 0:
        return 0.0

    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)

    return inter / (area_a + area_b - inter + 1e-6)

class IOUTracker:
    def __init__(self, iou_thresh=0.4, max_age=8):
        self.tracks = []
        self.next_id = 0
        self.iou_thresh = iou_thresh
        self.max_age = max_age

    def update(self, dets):
        for t in self.tracks:
            t.last_seen += 1

        outputs = []

        for xyxy, label in dets:
            best_iou, best_track = 0, None

            for t in self.tracks:
                i = iou(xyxy, t.xyxy)
                if i > best_iou:
                    best_iou = i
                    best_track = t

            if best_iou > self.iou_thresh:
                best_track.xyxy = xyxy
                best_track.last_seen = 0
                outputs.append((best_track.id, xyxy, label))
            else:
                t = Track(self.next_id, xyxy)
                self.next_id += 1
                self.tracks.append(t)
                outputs.append((t.id, xyxy, label))

        self.tracks = [t for t in self.tracks if t.last_seen <= self.max_age]

        return outputs

tracker = IOUTracker()

# -------------------------
# Tailgating storage
# -------------------------
tailgating_start = {}
violations_data = []   # JSON storage

# -------------------------
# Video
# -------------------------
video_path = r"C:\Users\harik\OneDrive\Desktop\DRIVER BEHAVIOU DETECTION AND ANALYSIS\Testvideo.mp4"
cap = cv2.VideoCapture(video_path)

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter("output1.mp4", fourcc,
                      cap.get(cv2.CAP_PROP_FPS),
                      (DISPLAY_W, DISPLAY_H))

# -------------------------
# MAIN LOOP
# -------------------------
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (DISPLAY_W, DISPLAY_H))

    results = model.predict(
        frame,
        conf=CONF_THRES,
        classes=vehicle_class_ids,
        imgsz=IMGSZ,
        device=0 if use_cuda else None,
        verbose=False
    )

    dets = []

    if results and len(results[0].boxes) > 0:
        for box in results[0].boxes:
            cls_id = int(box.cls[0])
            raw_label = model.names[cls_id].lower()

            if raw_label not in label_map:
                continue

            label = label_map[raw_label]
            x1, y1, x2, y2 = map(int, box.xyxy[0])

            dets.append(((x1, y1, x2, y2), label))

    tracks = tracker.update(dets)

    for tid, (x1, y1, x2, y2), label in tracks:

        center_x = DISPLAY_W // 2
        obj_center = (x1 + x2) // 2

        if abs(obj_center - center_x) > 150:
            continue

        h_pix = max(1, y2 - y1)
        real_h = REAL_HEIGHTS[label]

        distance = (real_h * FOCAL_LENGTH) / h_pix
        safe = SAFE_DIST[label]

        risk = safe / distance
        is_tailgating = distance < safe

        # TIMER
        if is_tailgating:
            if tid not in tailgating_start:
                tailgating_start[tid] = time.time()
            elapsed = time.time() - tailgating_start[tid]
        else:
            if tid in tailgating_start:
                del tailgating_start[tid]
            elapsed = 0

        # COLOR
        if risk > 1.5:
            color = (0, 0, 255)
        elif risk > 1.0:
            color = (0, 255, 255)
        else:
            color = (0, 255, 0)

        text = f"{label} {int(distance)}m"

        if is_tailgating:
            text += f" 🚨 {elapsed:.1f}s"

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, text, (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # -------------------------
        # JSON LOGGING
        # -------------------------
        if is_tailgating:
            violations_data.append({
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "track_id": tid,
                "vehicle_type": label,
                "distance_m": round(distance, 2),
                "safe_distance_m": safe,
                "risk": round(risk, 2),
                "tailgating_duration_s": round(elapsed, 2)
            })

    out.write(frame)
    cv2.imshow("Tailgating Detection", frame)

    if cv2.waitKey(1) == 27:
        break

# -------------------------
# SAVE JSON
# -------------------------
with open("violations.json", "w") as f:
    json.dump(violations_data, f, indent=4)

cap.release()
out.release()
cv2.destroyAllWindows()