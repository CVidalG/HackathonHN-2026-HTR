import argparse
import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from collections import Counter
from typing import List, Tuple

# --- HELPER FUNCTIONS ---

def moving_average(values: np.ndarray, window_size: int) -> np.ndarray:
    return np.convolve(values, np.ones(window_size), "same") / window_size

def get_horizontal_breakpoints(word_box_heatmap: np.ndarray, window_size: int = 10) -> List[int]:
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
    values = (word_box_heatmap != 255).sum(axis=0)
    moving_averages = moving_average(values=values, window_size=window_size)
    breakpoints = find_peaks(-moving_averages, prominence=word_box_heatmap.shape[0] // divisor)[0]
    return breakpoints

def unify_rows(df: pd.DataFrame) -> pd.DataFrame:
    df["y_mean"] = (df["y1"] + df["y2"]) / 2
    df = df.sort_values(by="y_mean")
    row_id = 0
    row_ids = [row_id]
    prev = df.iloc[0]
    for i in range(1, len(df)):
        next_ = df.iloc[i]
        if (prev["y1"] <= next_["y_mean"] <= prev["y2"]) and (next_["y1"] <= prev["y_mean"] <= next_["y2"]):
            pass
        else:
            row_id += 1
        row_ids.append(row_id)
        prev = next_
    df["row_id"] = row_ids
    return df

def unify_paragraphs(detections: pd.DataFrame, group_by: str = "paragraph_id") -> pd.DataFrame:
    min_values = detections.groupby(group_by)[["x1", "y1"]].min()
    max_values = detections.groupby(group_by)[["x2", "y2"]].max()
    group_coordinates_items = list(pd.concat((min_values, max_values), axis=1).iterrows())
    group_mapping = {group_id: group_id for group_id in detections[group_by].unique()}
    median_box_width = np.median(detections["x2"] - detections["x1"])
    median_box_height = np.median(detections["y2"] - detections["y1"])

    for group_id1, coordinates1 in group_coordinates_items:
        for group_id2, coordinates2 in group_coordinates_items:
            if group_id1 >= group_id2: continue
            x_intersection = min(coordinates1["x2"], coordinates2["x2"]) - max(coordinates1["x1"], coordinates2["x1"])
            y_intersection = min(coordinates1["y2"], coordinates2["y2"]) - max(coordinates1["y1"], coordinates2["y1"])
            if x_intersection > median_box_width and y_intersection > median_box_height:
                group_mapping[group_id2] = group_id1

    for child, parent in group_mapping.items():
        while parent != group_mapping[parent]:
            parent = group_mapping[parent]
            group_mapping[child] = parent

    detections[group_by] = detections[group_by].map(group_mapping)

    detections["row_id"] = 0 
    
    for group_id in detections[group_by].unique():
        group_mask = detections[group_by] == group_id
        group_df = detections[group_mask].copy()
        if len(group_df) > 0:
            group_df = unify_rows(group_df)
            detections.loc[group_mask, "row_id"] = group_df["row_id"]
            detections.loc[group_mask, "y_mean"] = group_df["y_mean"]
    
    detections["row_composite_id"] = detections[group_by].astype(str) + "_" + detections["row_id"].astype(str)
    return detections

def improve_row_grouping(detections: pd.DataFrame) -> pd.DataFrame:
    if len(detections) < 2: return detections
    median_height = (detections["y2"] - detections["y1"]).median()
    threshold_width = np.percentile(detections["x2"] - detections["x1"], 5)
    
    try:
        group_heights = detections.groupby("row_composite_id").apply(lambda x: x["y2"].max() - x["y1"].min())
    except ValueError:
        return detections

    if group_heights.empty: return detections
    
    big_groups = set(group_heights[group_heights > 1.4 * median_height].index)
    num_stripes = 30

    for group in big_groups:
        group_mask = detections["row_composite_id"] == group
        group_df = detections[group_mask].copy()
        if len(group_df) <= 1: continue
        group_width = group_df["x2"].max() - group_df["x1"].min()
        if group_width == 0: continue
        count_threshold = num_stripes * threshold_width / group_width
        candidate_num_rows = []
        for x_coord in np.linspace(group_df["x1"].min(), group_df["x2"].max(), num_stripes):
            candidate_num_rows.append(((x_coord >= group_df["x1"]) & (x_coord <= group_df["x2"])).sum())
        thresholded_candidates = [num_rows for num_rows, count in sorted(Counter(candidate_num_rows).items(), reverse=True) if count > count_threshold]
        if not thresholded_candidates: continue
        max_row_count = thresholded_candidates[0]

        if max_row_count > 1:
            group_df["y_mean"] = (group_df["y1"] + group_df["y2"]) / 2
            threshold_height = (group_df["y2"].max() - group_df["y1"].min()) / max_row_count
            threshold_min = group_df["y1"].min()
            group_suffix = 0
            while threshold_min < group_df["y2"].max():
                threshold_max = threshold_min + threshold_height
                threshold_mask = (group_df["y_mean"] > threshold_min) & (group_df["y_mean"] <= threshold_max)
                if threshold_mask.any():
                    group_df.loc[threshold_mask, "row_composite_id"] = group_df.loc[threshold_mask, "row_composite_id"] + f"_{group_suffix}"
                group_suffix += 1
                threshold_min = threshold_max
            detections.loc[group_mask] = group_df
    return detections

def detect_layout(detections: pd.DataFrame, image_shape: Tuple[int, ...], median_multiplier: int = 5, window_size: int = 15, divisor: int = 4) -> pd.DataFrame:
    word_box_heatmap = np.full(shape=image_shape[:2], fill_value=255, dtype=np.uint8)
    for x1, y1, x2, y2 in detections[["x1", "y1", "x2", "y2"]].values:
        word_box_heatmap[int(y1):int(y2), int(x1):int(x2)] = 0

    detections["y_mean"] = (detections["y1"] + detections["y2"]) / 2
    detections["x_mean"] = (detections["x1"] + detections["x2"]) / 2
    paragraph_name = "paragraph_id"
    detections[paragraph_name] = -1
    paragraph_id = 0
    height_median = (detections["y2"] - detections["y1"]).median()
    
    if np.isnan(height_median): return detections

    horizontal_breakpoints = [0] + get_horizontal_breakpoints(word_box_heatmap, window_size=max(1, int(height_median / 2))) + [image_shape[0]]

    for y_min, y_max in zip(horizontal_breakpoints[:-1], horizontal_breakpoints[1:]):
        if y_max - y_min < median_multiplier * height_median:
            group_mask = (detections["y_mean"] > y_min) & (detections["y_mean"] <= y_max)
            detections.loc[group_mask, paragraph_name] = paragraph_id
            paragraph_id += 1
        else:
            vertical_breakpoints = [0] + list(get_vertical_breakpoints(word_box_heatmap[y_min:y_max], divisor, window_size)) + [image_shape[1] + 1]
            for x_min, x_max in zip(vertical_breakpoints[:-1], vertical_breakpoints[1:]):
                group_mask = (detections["x_mean"] > x_min) & (detections["x_mean"] <= x_max) & (detections["y_mean"] > y_min) & (detections["y_mean"] <= y_max)
                if not detections[group_mask].empty:
                    detections.loc[group_mask, paragraph_name] = paragraph_id
                    paragraph_id += 1

    detections = unify_paragraphs(detections, group_by=paragraph_name)
    detections = improve_row_grouping(detections)
    return detections

# --- MAIN LOGIC ---

def main():
    parser = argparse.ArgumentParser(description="Trie les lignes YOLO, affiche l'ordre et sauvegarde le TXT.")
    parser.add_argument("--img", required=True, help="Chemin vers l'image source")
    parser.add_argument("--txt", required=True, help="Chemin vers le fichier TXT YOLO")
    parser.add_argument("--out", default="result_sorted.jpg", help="Nom de l'image de sortie (visualisation)")
    parser.add_argument("--out_txt", default="result_sorted.txt", help="Nom du fichier TXT trié de sortie")
    args = parser.parse_args()

    # 1. Chargement Image
    img = cv2.imread(args.img)
    if img is None:
        raise FileNotFoundError(f"Image introuvable : {args.img}")
    h_img, w_img = img.shape[:2]

    # 2. Chargement YOLO
    try:
        data = pd.read_csv(args.txt, sep=" ", header=None, names=["class", "xc", "yc", "w", "h"])
    except Exception:
        print("Fichier TXT vide ou invalide.")
        return

    # 3. Préparation Dataframe (Copie pour garder les colonnes originales)
    df = data.copy()
    df["x1"] = ((data["xc"] - data["w"] / 2) * w_img).astype(int).clip(0, w_img)
    df["y1"] = ((data["yc"] - data["h"] / 2) * h_img).astype(int).clip(0, h_img)
    df["x2"] = ((data["xc"] + data["w"] / 2) * w_img).astype(int).clip(0, w_img)
    df["y2"] = ((data["yc"] + data["h"] / 2) * h_img).astype(int).clip(0, h_img)
    
    # 4. Tri via Algorithme Layout
    df = detect_layout(df, (h_img, w_img))
    
    # Tri Final : Paragraphe -> Ligne -> Position X
    df["row_id"] = df["row_id"].astype(int)
    df_sorted = df.sort_values(by=["paragraph_id", "row_id", "x1"]).reset_index(drop=True)

    # 5. Sauvegarde du fichier TXT trié (Format YOLO : class xc yc w h)
    with open(args.out_txt, "w") as f:
        for _, row in df_sorted.iterrows():
            line = f"{int(row['class'])} {row['xc']} {row['yc']} {row['w']} {row['h']}\n"
            f.write(line)

    # 6. Visualisation
    vis_img = img.copy()
    for idx, row in df_sorted.iterrows():
        x1, y1, x2, y2 = int(row["x1"]), int(row["y1"]), int(row["x2"]), int(row["y2"])
        
        color = (0, 255, 0)
        cv2.rectangle(vis_img, (x1, y1), (x2, y2), color, 2)
        
        label = str(idx)
        font_scale = 0.8
        thickness = 2
        (text_w, text_h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        
        cv2.rectangle(vis_img, (x1, y1 - text_h - 5), (x1 + text_w, y1), color, -1)
        cv2.putText(vis_img, label, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 0), thickness)

    cv2.imwrite(args.out, vis_img)
    print(f"Terminé. {len(df_sorted)} lignes triées.")
    print(f"Image sauvegardée : {args.out}")
    print(f"TXT sauvegardé : {args.out_txt}")

if __name__ == "__main__":
    main()