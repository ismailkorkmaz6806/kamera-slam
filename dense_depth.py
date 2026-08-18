"""
dense_depth.py

Depth Anything V2 Small modeliyle piksel bazında derinlik tahmini.
Her RGB kare için H×W boyutunda bir derinlik haritası üretir.

Model ilk çağrıda HuggingFace'ten indirilir (~100 MB),
sonraki çalışmalarda yerel cache'ten yüklenir.

Kullanım:
    estimator = DepthEstimator(device="cuda")
    depth_map = estimator.estimate(frame)   # H×W float32
"""

import cv2
import numpy as np
import torch
from transformers import AutoImageProcessor, AutoModelForDepthEstimation


class DepthEstimator:
    """
    Depth Anything V2 Small modelini saran sınıf.

    - __init__  : modeli ve processor'ı yükler
    - estimate  : BGR frame → H×W derinlik haritası
    """

    def __init__(
        self,
        device="cuda",
        model_name="depth-anything/Depth-Anything-V2-Small-hf",
    ):
        """
        device:      "cuda" (GPU) veya "cpu"
        model_name:  HuggingFace model adı / yerel yol
        """

        self.device = device

        print(f"[Depth] Model yükleniyor: {model_name} ...")

        self.processor = AutoImageProcessor.from_pretrained(model_name)

        self.model = AutoModelForDepthEstimation.from_pretrained(
            model_name
        )
        self.model.to(device)
        self.model.eval()

        print(f"[Depth] Model hazır ({device}).")

    # ---------------------------------------------------------

    @torch.no_grad()
    def estimate(self, frame):
        """
        BGR OpenCV frame alır, orijinal çözünürlükte derinlik
        haritası döndürür.

        Döndürür:
            depth_map  –  H×W float32 numpy array
                          Büyük değer = daha uzak piksel.
        """

        # BGR → RGB (model RGB bekler)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Processor: resize + normalize → tensor
        inputs = self.processor(images=rgb, return_tensors="pt")
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        # Model çıkarımı
        outputs = self.model(**inputs)
        predicted_depth = outputs.predicted_depth          # 1×H'×W'

        # Orijinal kare boyutuna bicubic interpolasyon
        h, w = frame.shape[:2]
        depth = torch.nn.functional.interpolate(
            predicted_depth.unsqueeze(1),
            size=(h, w),
            mode="bicubic",
            align_corners=False,
        ).squeeze()

        return depth.cpu().numpy().astype(np.float32)
