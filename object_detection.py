"""
object_detection.py

İki modelli nesne tespiti sistemi:

  1) COCO modeli (yolov8n.pt) -> 80 genel nesne (insan, monitör, sandalye vb.)
  2) Özel model (best.pt) -> beyaz yazı tahtası (whiteboard)

Her iki modelin sonuçları birleştirilip optimize edilmiş güven eşiğiyle döndürülür.
"""

import cv2
import os
from ultralytics import YOLO


class ObjectDetector:

    # COCO sınıf isimlerini Türkçe/özel isimlere çevir
    NAME_MAP = {
        "person": "insan",
        "tv": "monitör",
        "chair": "ofis sandalyesi",
        "laptop": "laptop",
        "keyboard": "klavye",
        "mouse": "fare",
        "cell phone": "telefon",
        "bottle": "şişe",
    }

    def __init__(
        self,
        model_path="yolov8n.pt",
        custom_model_path="runs/detect/runs/custom_detect/weights/best.pt",
        device="cuda",
        conf_threshold=0.35,  # İnsanları ve nesneleri rahat yakalamak için 0.35'e çekildi
    ):
        """
        model_path:        COCO ile eğitilmiş ana model
        custom_model_path: Özel eğitilmiş model (whiteboard vb.)
        device:            "cuda" (GPU) veya "cpu"
        conf_threshold:    minimum güven skoru (0-1)
        """

        # -------------------------------------------------
        # ANA MODEL (COCO - 80 sınıf)
        # -------------------------------------------------
        self.model = YOLO(model_path)
        self.model.to(device)
        print(f"COCO modeli yüklendi ({device}).")

        # -------------------------------------------------
        # ÖZEL MODEL (Whiteboard)
        # -------------------------------------------------
        self.custom_model = None

        if custom_model_path and os.path.exists(custom_model_path):
            self.custom_model = YOLO(custom_model_path)
            self.custom_model.to(device)
            print(f"Özel model yüklendi: {custom_model_path}")
        else:
            print(
                "Özel model bulunamadı, sadece COCO modeli aktif. "
                "Whiteboard tespiti için önce train.py çalıştırın."
            )

        self.conf_threshold = conf_threshold
        self.device = device

    def detect(self, frame):
        """
        Bir kare üzerinde nesne tespiti yapar.
        Hem COCO hem özel model sonuçlarını birleştirir.
        """
        detections = []

        # -------------------------------------------------
        # 1. COCO MODELİ İLE TESPİT
        # -------------------------------------------------
        coco_results = self.model(
            frame,
            conf=self.conf_threshold,
            verbose=False
        )

        for box in coco_results[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_id = int(box.cls[0])
            class_name = self.model.names[class_id]
            confidence = float(box.conf[0])

            display_name = self.NAME_MAP.get(class_name, class_name)

            detections.append({
                "class_name": display_name,
                "confidence": confidence,
                "box": (int(x1), int(y1), int(x2), int(y2)),
                "source": "coco",
            })

        # -------------------------------------------------
        # 2. ÖZEL MODEL İLE TESPİT (varsa)
        # -------------------------------------------------
        if self.custom_model is not None:
            custom_results = self.custom_model(
                frame,
                conf=self.conf_threshold,
                verbose=False
            )

            for box in custom_results[0].boxes:
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                class_id = int(box.cls[0])
                class_name = self.custom_model.names[class_id]
                confidence = float(box.conf[0])

                detections.append({
                    "class_name": class_name,
                    "confidence": confidence,
                    "box": (int(x1), int(y1), int(x2), int(y2)),
                    "source": "custom",
                })

        return detections

    @staticmethod
    def draw_detections(frame, detections):
        """Tespit edilen nesneleri kutu + isim + güven skoruyla çizer."""
        annotated = frame.copy()

        COLOR_MAP = {
            "insan": (0, 255, 0),             # Yeşil
            "person": (0, 255, 0),            # Yeşil
            "monitör": (255, 165, 0),         # Turuncu
            "ofis sandalyesi": (255, 0, 255), # Magenta
            "laptop": (255, 255, 0),          # Cyan
            "whiteboard": (0, 255, 255),      # Sarı
            "Whiteboard": (0, 255, 255),      # Sarı
            "WhiteBoard": (0, 255, 255),      # Sarı
            "board": (0, 255, 255),           # Sarı
        }

        DEFAULT_COLOR = (0, 165, 255)

        for det in detections:
            x1, y1, x2, y2 = det["box"]
            label = f"{det['class_name']} {det['confidence']:.2f}"

            color = COLOR_MAP.get(det["class_name"], DEFAULT_COLOR)

            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            cv2.putText(
                annotated,
                label,
                (x1, max(y1 - 10, 15)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                color,
                2
            )

        return annotated