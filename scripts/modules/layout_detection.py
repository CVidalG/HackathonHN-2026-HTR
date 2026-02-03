"""
Module de détection de mise en page pour l'analyse de documents.
Contient les fonctions pour détecter les paragraphes, lignes et colonnes.
"""

import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from collections import Counter
from typing import List


def moving_average(values: np.ndarray, window_size: int) -> np.ndarray:
    """
    Calcule la moyenne mobile d'un tableau de valeurs.
    
    Args:
        values: Tableau de valeurs
        window_size: Taille de la fenêtre
        
    Returns:
        Tableau avec les moyennes mobiles
    """
    return np.convolve(values, np.ones(window_size), "same") / window_size


def get_horizontal_breakpoints(word_box_heatmap: np.ndarray, window_size: int = 10) -> List[int]:
    """
    Détecte les points de séparation horizontaux dans une image.
    
    Args:
        word_box_heatmap: Carte de chaleur des boîtes de mots
        window_size: Taille de la fenêtre pour la moyenne mobile
        
    Returns:
        Liste des coordonnées y des points de séparation
    """
    horizontal_whites = np.where(
        moving_average((word_box_heatmap != 255).sum(axis=1), window_size).astype(int) == 0
    )[0]
    y_breakpoints, window = [], []
    
    for index in horizontal_whites:
        if len(window) == 0:
            window.append(index)
        else:
            if window[-1] != index - 1:
                y_breakpoints.append(window[len(window) // 2])
                window = [index]
            else:
                window.append(index)
    
    if len(window) != 0:
        y_breakpoints.append(window[len(window) // 2])
    
    return y_breakpoints


def get_vertical_breakpoints(word_box_heatmap: np.ndarray, divisor: int = 4, window_size: int = 100) -> np.ndarray:
    """
    Détecte les points de séparation verticaux dans une image.
    
    Args:
        word_box_heatmap: Carte de chaleur des boîtes de mots
        divisor: Diviseur pour le calcul de la prominence
        window_size: Taille de la fenêtre pour la moyenne mobile
        
    Returns:
        Tableau des coordonnées x des points de séparation
    """
    values = (word_box_heatmap != 255).sum(axis=0)
    moving_averages = moving_average(values=values, window_size=window_size)
    return find_peaks(-moving_averages, prominence=word_box_heatmap.shape[0] // divisor)[0]


def unify_rows(df: pd.DataFrame) -> pd.DataFrame:
    """
    Unifie les lignes qui se chevauchent verticalement.
    
    Args:
        df: DataFrame avec les coordonnées des boîtes
        
    Returns:
        DataFrame avec les row_id assignés
    """
    df["y_mean"] = (df["y1"] + df["y2"]) / 2
    df = df.sort_values(by="y_mean")
    row_id = 0
    row_ids = [row_id]
    prev = df.iloc[0]
    
    for i in range(1, len(df)):
        next_ = df.iloc[i]
        if not ((prev["y1"] <= next_["y_mean"] <= prev["y2"]) and 
                (next_["y1"] <= prev["y_mean"] <= prev["y2"])):
            row_id += 1
        row_ids.append(row_id)
        prev = next_
    
    df["row_id"] = row_ids
    return df


def unify_paragraphs(detections: pd.DataFrame, group_by: str = "paragraph_id") -> pd.DataFrame:
    """
    Unifie les paragraphes qui se chevauchent.
    
    Args:
        detections: DataFrame avec les détections
        group_by: Colonne à utiliser pour le regroupement
        
    Returns:
        DataFrame avec les paragraphes unifiés
    """
    min_vals = detections.groupby(group_by)[["x1", "y1"]].min()
    max_vals = detections.groupby(group_by)[["x2", "y2"]].max()
    coords = list(pd.concat((min_vals, max_vals), axis=1).iterrows())
    mapping = {gid: gid for gid in detections[group_by].unique()}
    med_w = np.median(detections["x2"] - detections["x1"])
    med_h = np.median(detections["y2"] - detections["y1"])

    for gid1, c1 in coords:
        for gid2, c2 in coords:
            if gid1 >= gid2:
                continue
            xi = min(c1["x2"], c2["x2"]) - max(c1["x1"], c2["x1"])
            yi = min(c1["y2"], c2["y2"]) - max(c1["y1"], c2["y1"])
            if xi > med_w and yi > med_h:
                mapping[gid2] = gid1

    for child, parent in mapping.items():
        while parent != mapping[parent]:
            parent = mapping[parent]
            mapping[child] = parent

    detections[group_by] = detections[group_by].map(mapping)
    detections["row_id"] = 0
    
    for gid in detections[group_by].unique():
        mask = detections[group_by] == gid
        if len(detections[mask]) > 0:
            sub = unify_rows(detections[mask].copy())
            detections.loc[mask, "row_id"] = sub["row_id"]
            detections.loc[mask, "y_mean"] = sub["y_mean"]
    
    detections["row_composite_id"] = (
        detections[group_by].astype(str) + "_" + detections["row_id"].astype(str)
    )
    return detections


def improve_row_grouping(detections: pd.DataFrame) -> pd.DataFrame:
    """
    Améliore le regroupement des lignes en détectant les lignes multiples.
    
    Args:
        detections: DataFrame avec les détections
        
    Returns:
        DataFrame avec un meilleur regroupement des lignes
    """
    if len(detections) < 2:
        return detections
    
    med_h = (detections["y2"] - detections["y1"]).median()
    thresh_w = np.percentile(detections["x2"] - detections["x1"], 5)
    
    try:
        group_h = detections.groupby("row_composite_id").apply(
            lambda x: x["y2"].max() - x["y1"].min()
        )
    except ValueError:
        return detections
    
    if group_h.empty:
        return detections
    
    for group in set(group_h[group_h > 1.4 * med_h].index):
        mask = detections["row_composite_id"] == group
        gdf = detections[mask].copy()
        
        if len(gdf) <= 1:
            continue
        
        gw = gdf["x2"].max() - gdf["x1"].min()
        if gw == 0:
            continue
        
        candidates = []
        for x in np.linspace(gdf["x1"].min(), gdf["x2"].max(), 30):
            candidates.append(((x >= gdf["x1"]) & (x <= gdf["x2"])).sum())
        
        valid = [
            n for n, c in sorted(Counter(candidates).items(), reverse=True)
            if c > (30 * thresh_w / gw)
        ]
        
        if not valid or valid[0] <= 1:
            continue
        
        max_rows = valid[0]
        
        if max_rows > 1:
            gdf["y_mean"] = (gdf["y1"] + gdf["y2"]) / 2
            th = (gdf["y2"].max() - gdf["y1"].min()) / max_rows
            tmin = gdf["y1"].min()
            suffix = 0
            
            while tmin < gdf["y2"].max():
                tmax = tmin + th
                tm = (gdf["y_mean"] > tmin) & (gdf["y_mean"] <= tmax)
                if tm.any():
                    gdf.loc[tm, "row_composite_id"] += f"_{suffix}"
                suffix += 1
                tmin = tmax
            
            detections.loc[mask] = gdf
    
    return detections


def detect_layout(detections: pd.DataFrame, shape: tuple, median_multiplier: int = 5, window_size: int = 15, divisor: int = 4) -> pd.DataFrame:
    """
    Détecte la mise en page complète du document.
    
    Args:
        detections: DataFrame avec les boîtes détectées
        shape: Forme de l'image (hauteur, largeur)
        median_multiplier: Multiplicateur pour la hauteur médiane lors de la détection de paragraphes
        window_size: Taille de la fenêtre pour la détection des breakpoints verticaux
        divisor: Diviseur pour le calcul de la prominence des breakpoints verticaux
        
    Returns:
        DataFrame enrichi avec les informations de mise en page
    """
    wb = np.full(shape[:2], 255, dtype=np.uint8)
    for x1, y1, x2, y2 in detections[["x1", "y1", "x2", "y2"]].values:
        wb[int(y1):int(y2), int(x1):int(x2)] = 0
    
    detections["y_mean"] = (detections["y1"] + detections["y2"]) / 2
    detections["x_mean"] = (detections["x1"] + detections["x2"]) / 2
    detections["paragraph_id"] = -1
    pid = 0
    hm = (detections["y2"] - detections["y1"]).median()
    
    if np.isnan(hm):
        return detections

    hbp = [0] + get_horizontal_breakpoints(wb, max(1, int(hm / 2))) + [shape[0]]
    
    for ymin, ymax in zip(hbp[:-1], hbp[1:]):
        if ymax - ymin < median_multiplier * hm:
            mask = (detections["y_mean"] > ymin) & (detections["y_mean"] <= ymax)
            detections.loc[mask, "paragraph_id"] = pid
            pid += 1
        else:
            vbp = [0] + list(get_vertical_breakpoints(wb[ymin:ymax], divisor, window_size)) + [shape[1] + 1]
            for xmin, xmax in zip(vbp[:-1], vbp[1:]):
                mask = (
                    (detections["x_mean"] > xmin) & 
                    (detections["x_mean"] <= xmax) &
                    (detections["y_mean"] > ymin) & 
                    (detections["y_mean"] <= ymax)
                )
                if not detections[mask].empty:
                    detections.loc[mask, "paragraph_id"] = pid
                    pid += 1
    
    return improve_row_grouping(unify_paragraphs(detections))
