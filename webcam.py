import json
import cv2
from ultralytics import YOLO

cfg = json.load(open("models/config.json"))
model = YOLO("models/best.pt")
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Camera nahi khula. Index 1 try karo.")
while True:
    ok, frame = cap.read()
    if not ok:
        break
    r = model.predict(frame, imgsz=cfg["imgsz"], conf=cfg["conf"], iou=cfg["iou"], verbose=False)[0]
    cv2.imshow("Press q to quit", r.plot())
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break
cap.release()
cv2.destroyAllWindows()
