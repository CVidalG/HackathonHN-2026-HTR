import base64
import os
import argparse
import mimetypes
from io import BytesIO
from pathlib import Path
from PIL import Image, ImageOps
from openai import OpenAI


def load_prompt(prompt_file):
    if not os.path.exists(prompt_file):
        raise FileNotFoundError(f"Fichier de prompt introuvable: {prompt_file}")
    
    with open(prompt_file, 'r', encoding='utf-8') as f:
        return f.read().strip()


def resize_and_encode(image_path, max_dimension=1024):
    try:
        mime_type, _ = mimetypes.guess_type(image_path)
        if not mime_type:
            mime_type = "image/jpeg"

        with Image.open(image_path) as img:
            img = ImageOps.exif_transpose(img)
            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")
            
            img.thumbnail((max_dimension, max_dimension))
            
            buffered = BytesIO()
            img.save(buffered, format="JPEG", quality=85)
            encoded_string = base64.b64encode(buffered.getvalue()).decode('utf-8')
            
            return f"data:{mime_type};base64,{encoded_string}"
    except Exception as e:
        print(f"Erreur lors du traitement de l'image {image_path}: {e}")
        return None


def prepare_context_messages(examples_dir, max_examples=3, example_prompt="Transcribe:"):
    few_shot_messages = []
    
    if not os.path.exists(examples_dir):
        print(f"Attention: Dossier GT introuvable: {examples_dir}")
        return few_shot_messages

    files = [f for f in os.listdir(examples_dir) 
             if f.lower().endswith(('.jpg', '.jpeg', '.png'))][:max_examples]
    
    for filename in sorted(files):
        img_full_path = os.path.join(examples_dir, filename)
        txt_full_path = os.path.splitext(img_full_path)[0] + ".txt"
        
        if os.path.exists(txt_full_path):
            encoded_img = resize_and_encode(img_full_path)
            if not encoded_img:
                continue

            with open(txt_full_path, 'r', encoding='utf-8') as f:
                transcription_example = f.read()
            
            few_shot_messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": example_prompt},
                    {"type": "image_url", "image_url": {"url": encoded_img}}
                ]
            })
            few_shot_messages.append({
                "role": "assistant", 
                "content": transcription_example
            })
    
    print(f"Chargé {len(few_shot_messages)//2} exemples depuis {examples_dir}")
    return few_shot_messages


def transcribe_with_openrouter(
    image_path, 
    gt_dir, 
    system_prompt_path, 
    user_prompt_path,
    api_key,
    model="google/gemini-3-flash-preview",
    max_examples=3,
    temperature=0.1
):

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )
    
    # Chargement des prompts depuis les fichiers
    system_content = load_prompt(system_prompt_path)
    user_content = load_prompt(user_prompt_path)
    
    print(f"Prompt système chargé depuis: {system_prompt_path}")
    print(f"Prompt utilisateur chargé depuis: {user_prompt_path}")
    
    system_instruction = {
        "role": "system",
        "content": system_content
    }
    
    # Utiliser le même prompt système pour les exemples
    context_messages = prepare_context_messages(gt_dir, max_examples, example_prompt="Transcribe:")
    target_encoded = resize_and_encode(image_path)
    
    if not target_encoded:
        raise Exception(f"Impossible de charger l'image: {image_path}")
    
    query_message = {
        "role": "user",
        "content": [
            {"type": "text", "text": user_content},
            {"type": "image_url", "image_url": {"url": target_encoded}}
        ]
    }
    
    messages_payload = [system_instruction] + context_messages + [query_message]
    
    # Appel API
    print(f"Envoi de la requête au modèle {model}...")
    
    try:
        completion = client.chat.completions.create(
            model=model,
            messages=messages_payload,
            temperature=temperature,
        )
        
        if completion and completion.choices:
            result_text = completion.choices[0].message.content
            return result_text
        else:
            raise Exception("Réponse vide de l'API")
            
    except Exception as e:
        raise Exception(f"Erreur API: {e}")


def main():
    parser = argparse.ArgumentParser(
        description="Transcription HTR via OpenRouter avec In-Context Learning"
    )
    parser.add_argument(
        "--img", 
        required=True, 
        help="Chemin vers l'image à transcrire"
    )
    parser.add_argument(
        "--gt_dir", 
        required=True, 
        help="Dossier contenant les exemples GT (images + .txt)"
    )
    parser.add_argument(
        "--prompts_dir",
        default="prompts",
        help="Dossier contenant les fichiers de prompts"
    )
    parser.add_argument(
        "--system_prompt", 
        default="system.txt",
        help="Nom du fichier de prompt système (dans prompts_dir)"
    )
    parser.add_argument(
        "--user_prompt", 
        default="user.txt",
        help="Nom du fichier de prompt utilisateur (dans prompts_dir)"
    )
    parser.add_argument(
        "--api_key",
        default=os.getenv("OPENROUTER_API_KEY"),
        help="Clé API OpenRouter (ou via variable OPENROUTER_API_KEY)"
    )
    parser.add_argument(
        "--model",
        default="google/gemini-3-flash-preview",
        help="Modèle à utiliser"
    )
    parser.add_argument(
        "--max_examples",
        type=int,
        default=3,
        help="Nombre maximum d'exemples à utiliser"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.1,
        help="Température du modèle"
    )
    parser.add_argument(
        "--output",
        help="Fichier de sortie pour sauvegarder la transcription"
    )
    
    args = parser.parse_args()
    
    if not args.api_key:
        print("Erreur: Clé API manquante. Utilisez --api_key ou la variable OPENROUTER_API_KEY")
        return
    
    # Construction des chemins complets des prompts
    system_prompt_path = os.path.join(args.prompts_dir, args.system_prompt)
    user_prompt_path = os.path.join(args.prompts_dir, args.user_prompt)
    
    try:
        result = transcribe_with_openrouter(
            image_path=args.img,
            gt_dir=args.gt_dir,
            system_prompt_path=system_prompt_path,
            user_prompt_path=user_prompt_path,
            api_key=args.api_key,
            model=args.model,
            max_examples=args.max_examples,
            temperature=args.temperature
        )
        
        print("\n--- TRANSCRIPTION ---\n")
        print(result)
        
        if args.output:
            with open(args.output, 'w', encoding='utf-8') as f:
                f.write(result)
            print(f"\nSauvegardé dans: {args.output}")
            
    except Exception as e:
        print(f"Erreur: {e}")


if __name__ == "__main__":
    main()