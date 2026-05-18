from ultralytics import YOLO
import cv2
import os

# Load YOLOv8 model (downloads automatically first time)
model = YOLO("yolov8n.pt")

os.makedirs("results", exist_ok=True)

print("[INFO] Starting object detection. Press ESC to stop.")
cam = cv2.VideoCapture(0)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    # Run detection
    results = model(frame, verbose=False)

    # Draw results on frame
    annotated = results[0].plot()

    # Print detected objects
    for r in results:
        for box in r.boxes:
            label = model.names[int(box.cls)]
            confidence = float(box.conf)
            print(f"  Detected: {label} ({confidence:.0%})")

    # Save result image
    cv2.imwrite("results/latest_detection.jpg", annotated)

cam.release()
print("[DONE] Results saved to results/")
