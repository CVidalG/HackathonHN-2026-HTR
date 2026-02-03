import argparse
from PIL import Image
from modules.data_processing import load_image, process_detections, get_crop_coordinates
from modules.model_wrappers import TrOCRMedievalWrapper, QwenWrapper, MiniCPMWrapper


def load_model(model_name: str, use_4bit: bool = True):
    """
    Charge le modèle HTR spécifié.
    
    Args:
        model_name: Nom du modèle ("trocr", "qwen4b", "qwen8b", "minicpm")
        use_4bit: Active la quantization 4-bit pour les modèles compatibles
        
    Returns:
        Instance du wrapper de modèle
    """
    if model_name == "trocr":
        return TrOCRMedievalWrapper(load_in_4bit=use_4bit)
    elif model_name == "qwen4b":
        return QwenWrapper("4B", load_in_4bit=use_4bit)
    elif model_name == "qwen8b":
        return QwenWrapper("8B", load_in_4bit=use_4bit)
    elif model_name == "minicpm":
        return MiniCPMWrapper(mode="ABBR")  # Peut être "ABBR" ou "NOT_ABBR"
    else:
        raise ValueError(f"Modèle non reconnu: {model_name}")


def transcribe_lines(df_sorted, pil_img, model, img_width, img_height, output_path):
    """
    Transcrit toutes les lignes détectées et écrit le résultat dans un fichier.
    
    Args:
        df_sorted: DataFrame avec les lignes triées
        pil_img: Image PIL source
        model: Wrapper du modèle HTR
        img_width: Largeur de l'image
        img_height: Hauteur de l'image
        output_path: Chemin du fichier de sortie
    """
    full_text = ""
    current_paragraph = -1
    current_row = -1

    with open(output_path, "w", encoding="utf-8") as f_out:
        for idx, row in df_sorted.iterrows():
            pid, rid = row["paragraph_id"], row["row_id"]
            
            # Gestion des paragraphes
            if pid != current_paragraph:
                if current_paragraph != -1:
                    f_out.write("\n\n")
                    full_text += "\n\n"
                current_paragraph = pid
                current_row = -1
            
            # Gestion des lignes
            if rid != current_row:
                if current_row != -1:
                    f_out.write("\n")
                    full_text += "\n"
                current_row = rid
            else:
                f_out.write(" ")
                full_text += " "

            # Extraction et transcription de la ligne
            margin = 0
            x1, y1, x2, y2 = get_crop_coordinates(
                row, margin=margin, 
                img_width=img_width, 
                img_height=img_height
            )
            crop = pil_img.crop((x1, y1, x2, y2))
            
            try:
                text = model.transcribe(crop)
                print(f"Ligne {idx}: {text}")
                f_out.write(text)
                f_out.flush()
            except Exception as e:
                print(f"Erreur ligne {idx}: {e}")


def main():
    """Fonction principale du pipeline HTR."""
    parser = argparse.ArgumentParser(description="Pipeline HTR")
    parser.add_argument("--img", required=True, help="Chemin vers l'image complète")
    parser.add_argument("--txt", required=True, help="Chemin vers le fichier TXT YOLO")
    parser.add_argument(
        "--model", 
        required=True, 
        choices=["trocr", "qwen4b", "qwen8b", "minicpm"], 
        help="Modèle HTR à utiliser"
    )
    parser.add_argument(
        "--out_txt", 
        default="transcription.txt", 
        help="Fichier de sortie pour la transcription"
    )
    parser.add_argument(
        "--no_4bit", 
        action="store_true", 
        help="Désactiver la quantization 4-bit (utiliser FP16/BF16)"
    )
    args = parser.parse_args()

    # Étape 1 : Chargement de l'image
    print("--- Étape 1 : Chargement de l'image ---")
    cv_img, h_img, w_img = load_image(args.img)
    print(f"Image chargée: {w_img}x{h_img}")

    # Étape 2 : Traitement des détections
    print("--- Étape 2 : Traitement des détections YOLO ---")
    try:
        df_sorted = process_detections(args.txt, h_img, w_img)
        print(f"Nombre de lignes détectées: {len(df_sorted)}")
    except Exception as e:
        print(f"Erreur: {e}")
        return

    # Étape 3 : Chargement du modèle
    use_4bit = not args.no_4bit
    print(f"--- Étape 3 : Chargement du modèle {args.model} (4-bit: {use_4bit}) ---")
    model = load_model(args.model, use_4bit=use_4bit)

    # Étape 4 : Transcription
    print("--- Étape 4 : Transcription des lignes ---")
    pil_img = Image.open(args.img).convert("RGB")
    transcribe_lines(df_sorted, pil_img, model, w_img, h_img, args.out_txt)
    
    print(f"\n✓ Transcription terminée: {args.out_txt}")


if __name__ == "__main__":
    main()
