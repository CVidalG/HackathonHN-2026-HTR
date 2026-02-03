"""
Module de detection YOLO pour les lignes de texte.
"""

import torch
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple


class YOLOLineDetector:
    """Detecteur de lignes utilisant YOLOv11."""
    
    def __init__(self, model_path: str = None):
        """
        Initialise le detecteur YOLO.
        
        Args:
            model_path: Chemin vers le modele YOLO (.pt)
        """
        from ultralytics import YOLO
        
        if model_path is None:
            # Chemin par defaut
            model_path = "models/LINES-bbox_YOLOv11n.pt"
        
        self.model_path = model_path
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Charge le modele YOLO."""
        from ultralytics import YOLO
        
        if not Path(self.model_path).exists():
            raise FileNotFoundError(f"Modele YOLO introuvable: {self.model_path}")
        
        print(f"Chargement du modele YOLO: {self.model_path}")
        self.model = YOLO(self.model_path)
        print("Modele YOLO charge avec succes")
    
    def detect(self, image_path: str, conf: float = 0.25) -> pd.DataFrame:
        """
        Detecte les lignes dans une image.
        
        Args:
            image_path: Chemin vers l'image
            conf: Seuil de confiance pour les detections
            
        Returns:
            DataFrame avec les detections (class, xc, yc, w, h)
        """
        if self.model is None:
            self._load_model()
        
        # Prediction
        results = self.model.predict(image_path, conf=conf, verbose=False)
        
        # Extraction des detections
        detections = []
        for result in results:
            if result.boxes is not None and len(result.boxes) > 0:
                boxes = result.boxes.xywhn.cpu().numpy()  # Format YOLO normalise
                classes = result.boxes.cls.cpu().numpy()
                
                for box, cls in zip(boxes, classes):
                    detections.append({
                        'class': int(cls),
                        'xc': float(box[0]),
                        'yc': float(box[1]),
                        'w': float(box[2]),
                        'h': float(box[3])
                    })
        
        if len(detections) == 0:
            print("Aucune ligne detectee")
            return pd.DataFrame(columns=['class', 'xc', 'yc', 'w', 'h'])
        
        df = pd.DataFrame(detections)
        print(f"Nombre de lignes detectees: {len(df)}")
        return df
    
    def detect_from_pil(self, pil_image, conf: float = 0.25) -> pd.DataFrame:
        """
        Detecte les lignes depuis une image PIL.
        
        Args:
            pil_image: Image PIL
            conf: Seuil de confiance
            
        Returns:
            DataFrame avec les detections
        """
        import tempfile
        import os
        
        # Sauvegarder temporairement l'image
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp:
            pil_image.save(tmp.name)
            tmp_path = tmp.name
        
        try:
            return self.detect(tmp_path, conf=conf)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
