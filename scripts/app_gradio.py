import gradio as gr
import numpy as np
import pandas as pd
import cv2
from PIL import Image, ImageDraw, ImageFont
import tempfile
import os
from modules.data_processing import convert_yolo_to_bbox, get_crop_coordinates
from modules.layout_detection import detect_layout
from modules.model_wrappers import TrOCRMedievalWrapper, QwenWrapper, MiniCPMWrapper
from modules.yolo_detection import YOLOLineDetector

MODELS_CACHE = {}
YOLO_DETECTOR = None


def get_yolo_detector():
    global YOLO_DETECTOR
    if YOLO_DETECTOR is None:
        YOLO_DETECTOR = YOLOLineDetector()
    return YOLO_DETECTOR


def get_model(model_name, use_4bit=True):
    """Charge ou recupere un modele depuis le cache."""
    cache_key = f"{model_name}_{use_4bit}"
    
    if cache_key not in MODELS_CACHE:
        print(f"Chargement du modele {model_name}...")
        if model_name == "trocr":
            MODELS_CACHE[cache_key] = TrOCRMedievalWrapper(load_in_4bit=use_4bit)
        elif model_name == "qwen4b":
            MODELS_CACHE[cache_key] = QwenWrapper("4B", load_in_4bit=use_4bit)
        elif model_name == "qwen8b":
            MODELS_CACHE[cache_key] = QwenWrapper("8B", load_in_4bit=use_4bit)
        elif model_name == "minicpm":
            MODELS_CACHE[cache_key] = MiniCPMWrapper(mode="ABBR")
    
    return MODELS_CACHE[cache_key]


def draw_detections(image, df_sorted):
    """
    Dessine les boites de detection avec numeros sur l'image.
    
    Args:
        image: Image PIL
        df_sorted: DataFrame avec les detections triees
        
    Returns:
        Image PIL avec les annotations
    """
    img = image.copy()
    draw = ImageDraw.Draw(img)
    
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 20)
    except:
        font = ImageFont.load_default()
    
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'cyan', 'magenta', 'yellow']
    
    for idx, row in df_sorted.iterrows():
        x1, y1, x2, y2 = int(row['x1']), int(row['y1']), int(row['x2']), int(row['y2'])
        pid = int(row['paragraph_id']) if 'paragraph_id' in row else 0
        color = colors[pid % len(colors)]
        
        draw.rectangle([x1, y1, x2, y2], outline=color, width=2)
        
        text = str(idx)
        bbox = draw.textbbox((x1, y1), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        draw.rectangle([x1, y1 - text_height - 4, x1 + text_width + 4, y1], fill=color)
        draw.text((x1 + 2, y1 - text_height - 2), text, fill='white', font=font)
    
    return img


def process_pipeline(image, model_name, use_4bit, conf_threshold):
    """
    Execute le pipeline complet HTR avec detection automatique.
    
    Args:
        image: Image PIL uploadee
        model_name: Nom du modele a utiliser
        use_4bit: Utiliser la quantization 4-bit
        conf_threshold: Seuil de confiance pour la detection YOLO
        
    Returns:
        Tuple (image_avec_detections, texte_transcrit)
    """
    if image is None:
        return None, "Veuillez uploader une image."
    
    try:
        # Conversion de l'image PIL en format compatible
        img_array = np.array(image)
        h_img, w_img = img_array.shape[:2]
        
        # Detection YOLO des lignes
        yolo_detector = get_yolo_detector()
        data = yolo_detector.detect_from_pil(image, conf=conf_threshold)
        
        if len(data) == 0:
            return None, "Aucune ligne detectee. Essayez de reduire le seuil de confiance."
        
        # Conversion en bounding boxes
        df = convert_yolo_to_bbox(data, w_img, h_img)
        
        # Detection de la mise en page
        df = detect_layout(df, (h_img, w_img))
        df["row_id"] = df["row_id"].astype(int)
        
        # Tri des lignes
        df_sorted = df.sort_values(by=["paragraph_id", "row_id", "x1"]).reset_index(drop=True)
        
        # Image avec detections
        img_with_boxes = draw_detections(image, df_sorted)
        
        # Chargement du modele
        model = get_model(model_name, use_4bit)
        
        # Transcription
        full_text = ""
        current_paragraph = -1
        current_row = -1
        
        for idx, row in df_sorted.iterrows():
            pid, rid = row["paragraph_id"], row["row_id"]
            
            # Gestion des paragraphes
            if pid != current_paragraph:
                if current_paragraph != -1:
                    full_text += "\n\n"
                current_paragraph = pid
                current_row = -1
            
            # Gestion des lignes
            if rid != current_row:
                if current_row != -1:
                    full_text += "\n"
                current_row = rid
            else:
                full_text += " "
            
            # Extraction de la ligne
            x1, y1, x2, y2 = get_crop_coordinates(row, margin=0, img_width=w_img, img_height=h_img)
            crop = image.crop((x1, y1, x2, y2))
            
            # Transcription
            try:
                text = model.transcribe(crop)
                full_text += text
            except Exception as e:
                full_text += f"[Erreur: {str(e)}]"
        
        return img_with_boxes, full_text
        
    except Exception as e:
        return None, f"Erreur: {str(e)}"


# Interface Gradio
with gr.Blocks(title="Pipeline HTR") as demo:
    gr.Markdown("# Pipeline HTR - Detection et Transcription")
    gr.Markdown("Uploadez une image")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Configuration")
            image_input = gr.Image(type="pil", label="Image a traiter")
            model_dropdown = gr.Dropdown(
                choices=["trocr", "qwen4b", "qwen8b", "minicpm"],
                value="trocr",
                label="Modele HTR"
            )
            use_4bit_checkbox = gr.Checkbox(
                value=False,
                label="Utiliser quantization 4-bit (plus lent au premier chargement)"
            )
            conf_slider = gr.Slider(
                minimum=0.1,
                maximum=0.9,
                value=0.5,
                step=0.05,
                label="Seuil de confiance YOLO"
            )
            process_btn = gr.Button("Traiter", variant="primary")
    
    with gr.Row():
        with gr.Column():
            gr.Markdown("### Detections et Tri")
            output_boxes = gr.Image(label="Lignes detectees")
        
        with gr.Column():
            gr.Markdown("### Transcription")
            output_text = gr.Textbox(
                label="Texte transcrit",
                lines=20,
                max_lines=30
            )
    
    # Event handler
    process_btn.click(
        fn=process_pipeline,
        inputs=[image_input, model_dropdown, use_4bit_checkbox, conf_slider],
        outputs=[output_boxes, output_text]
    )


if __name__ == "__main__":
    demo.launch(share=False, server_name="", server_port=7861)
