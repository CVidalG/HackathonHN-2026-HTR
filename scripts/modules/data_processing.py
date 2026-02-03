"""
Module de traitement des données pour le pipeline HTR.
Gère le chargement, la conversion et le tri des détections YOLO.
"""

import cv2
import pandas as pd
from typing import Tuple
from .layout_detection import detect_layout


def load_image(img_path: str) -> Tuple[any, int, int]:
    """
    Charge une image et retourne l'image avec ses dimensions.
    
    Args:
        img_path: Chemin vers l'image
        
    Returns:
        Tuple (image_cv2, hauteur, largeur)
        
    Raises:
        FileNotFoundError: Si l'image n'existe pas
    """
    cv_img = cv2.imread(img_path)
    if cv_img is None:
        raise FileNotFoundError(f"Image introuvable: {img_path}")
    
    h_img, w_img = cv_img.shape[:2]
    return cv_img, h_img, w_img


def load_yolo_detections(txt_path: str) -> pd.DataFrame:
    """
    Charge les détections YOLO depuis un fichier texte.
    
    Args:
        txt_path: Chemin vers le fichier YOLO
        
    Returns:
        DataFrame avec les colonnes: class, xc, yc, w, h
        
    Raises:
        Exception: Si le fichier est vide ou invalide
    """
    try:
        data = pd.read_csv(
            txt_path, 
            sep=" ", 
            header=None, 
            names=["class", "xc", "yc", "w", "h"]
        )
        return data
    except Exception as e:
        raise Exception(f"Erreur lors du chargement du fichier YOLO: {e}")


def convert_yolo_to_bbox(data: pd.DataFrame, img_width: int, img_height: int) -> pd.DataFrame:
    """
    Convertit les coordonnées YOLO normalisées en coordonnées de boîtes englobantes.
    
    Args:
        data: DataFrame avec les détections YOLO
        img_width: Largeur de l'image
        img_height: Hauteur de l'image
        
    Returns:
        DataFrame avec les colonnes: x1, y1, x2, y2
    """
    df = pd.DataFrame()
    df["x1"] = ((data["xc"] - data["w"] / 2) * img_width).astype(int).clip(0, img_width)
    df["y1"] = ((data["yc"] - data["h"] / 2) * img_height).astype(int).clip(0, img_height)
    df["x2"] = ((data["xc"] + data["w"] / 2) * img_width).astype(int).clip(0, img_width)
    df["y2"] = ((data["yc"] + data["h"] / 2) * img_height).astype(int).clip(0, img_height)
    return df


def process_detections(txt_path: str, img_height: int, img_width: int) -> pd.DataFrame:
    """
    Traite les détections complètes: chargement, conversion et détection de layout.
    
    Args:
        txt_path: Chemin vers le fichier YOLO
        img_height: Hauteur de l'image
        img_width: Largeur de l'image
        
    Returns:
        DataFrame trié avec les informations de layout (paragraph_id, row_id, etc.)
    """
    # Chargement des détections YOLO
    data = load_yolo_detections(txt_path)
    
    # Conversion en bounding boxes
    df = convert_yolo_to_bbox(data, img_width, img_height)
    
    # Détection de la mise en page
    df = detect_layout(df, (img_height, img_width))
    
    # Conversion des row_id en entiers
    df["row_id"] = df["row_id"].astype(int)
    
    # Tri par paragraphe, ligne et position horizontale
    df_sorted = df.sort_values(by=["paragraph_id", "row_id", "x1"]).reset_index(drop=True)
    
    return df_sorted


def get_crop_coordinates(row: pd.Series, margin: int = 0, img_width: int = None, img_height: int = None) -> Tuple[int, int, int, int]:
    """
    Calcule les coordonnées de crop pour une boîte englobante avec marge.
    
    Args:
        row: Série pandas avec x1, y1, x2, y2
        margin: Marge à ajouter autour de la boîte
        img_width: Largeur maximale de l'image
        img_height: Hauteur maximale de l'image
        
    Returns:
        Tuple (x1, y1, x2, y2) pour le crop
    """
    x1 = max(0, int(row["x1"]) - margin)
    y1 = max(0, int(row["y1"]) - margin)
    x2 = int(row["x2"]) + margin
    y2 = int(row["y2"]) + margin
    
    if img_width is not None:
        x2 = min(img_width, x2)
    if img_height is not None:
        y2 = min(img_height, y2)
    
    return x1, y1, x2, y2
