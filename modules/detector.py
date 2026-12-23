from pathlib import Path
from ultralytics import YOLO
import cv2

class ObjectDetector:
    TARGETS = {"person", "cat", "dog"}
    def __init__(self, model_path="models/yolov8n.pt"):
        p = Path(model_path); p.parent.mkdir(parents=True, exist_ok=True)
        self.model = YOLO(str(p) if p.exists() else "yolov8n.pt")
    def detect(self, image, confidence=0.35):
        result = self.model.predict(image, conf=confidence, verbose=False)[0]
        output = image.copy()
        detections = []
        if result.boxes is not None:
            for box in result.boxes:
                name = self.model.names[int(box.cls.item())]
                if name not in self.TARGETS: continue
                score = float(box.conf.item())
                x1,y1,x2,y2 = map(int, box.xyxy[0].tolist())
                detections.append({"object":name,"confidence":round(score,4),"x1":x1,"y1":y1,"x2":x2,"y2":y2})
                cv2.rectangle(output,(x1,y1),(x2,y2),(40,220,40),2)
                cv2.putText(output,f"{name} {score:.2f}",(x1,max(20,y1-8)),cv2.FONT_HERSHEY_SIMPLEX,.6,(40,220,40),2)
        return output, detections
