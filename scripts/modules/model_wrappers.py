"""
Module contenant les wrappers pour les différents modèles HTR.
Supporte TrOCR, Qwen3-VL, et MiniCPM avec quantization 4-bit optionnelle.
"""

import torch
from PIL import Image
from abc import ABC, abstractmethod


class ModelWrapper(ABC):
    """Classe de base abstraite pour les wrappers de modèles HTR."""
    
    @abstractmethod
    def transcribe(self, image: Image.Image) -> str:
        """
        Transcrit le texte d'une image.
        
        Args:
            image: Image PIL à transcrire
            
        Returns:
            Texte transcrit
        """
        raise NotImplementedError


class TrOCRMedievalWrapper(ModelWrapper):
    """Wrapper pour le modèle TrOCR médiéval."""
    
    def __init__(self, load_in_4bit: bool = False):
        """
        Initialise le modèle TrOCR.
        
        Args:
            load_in_4bit: Non utilisé pour TrOCR (modèle léger)
        """
        print("Loading TrOCR Medieval...")
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.processor = TrOCRProcessor.from_pretrained('medieval-data/trocr-medieval-base')
        self.model = VisionEncoderDecoderModel.from_pretrained('medieval-data/trocr-medieval-base')
        self.model.to(self.device)

    def transcribe(self, image: Image.Image) -> str:
        """Transcrit une image avec TrOCR."""
        pixel_values = self.processor(
            images=image.convert("RGB"), 
            return_tensors="pt"
        ).pixel_values.to(self.device)
        
        generated_ids = self.model.generate(pixel_values)
        return self.processor.batch_decode(generated_ids, skip_special_tokens=True)[0]


class QwenWrapper(ModelWrapper):
    """Wrapper pour le modèle Qwen3-VL avec adapter Catmus."""
    
    def __init__(self, size: str = "4B", load_in_4bit: bool = True):
        """
        Initialise le modèle Qwen3-VL.
        
        Args:
            size: Taille du modèle ("4B" ou "8B")
            load_in_4bit: Active la quantization 4-bit
        """
        print(f"Loading Qwen3-VL-{size} Catmus (Optimized)...")
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration, BitsAndBytesConfig
        from peft import PeftModel
        
        base_name = f"Qwen/Qwen3-VL-{size}-Instruct"
        adapter_name = f"small-models-for-glam/Qwen3-VL-{size}-catmus"
        
        # Configuration de la quantization
        bnb_config = None
        if load_in_4bit:
            print(" -> Activation de la quantization 4-bit (bitsandbytes)")
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True
            )

        # Utilisation de SDPA pour éviter la dépendance à flash_attn
        attn_impl = "sdpa"

        # Chargement du modèle de base
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            base_name,
            quantization_config=bnb_config,
            torch_dtype=torch.float16,
            device_map="auto",
            cache_dir="/mnt/chahan/",
            attn_implementation=attn_impl
        )
        
        # Chargement de l'adapter LoRA
        self.model = PeftModel.from_pretrained(self.model, adapter_name)
        self.processor = AutoProcessor.from_pretrained(base_name)
        self.device = self.model.device

    def transcribe(self, image: Image.Image) -> str:
        """Transcrit une image avec Qwen3-VL."""
        messages = [{
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": "Transcribe the text shown in this image."},
            ],
        }]
        
        inputs = self.processor.apply_chat_template(
            messages, 
            tokenize=True, 
            add_generation_prompt=True,
            return_dict=True, 
            return_tensors="pt"
        ).to(self.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=256)
        
        generated_ids_trimmed = [
            out_ids[len(in_ids):] 
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]
        
        return self.processor.batch_decode(
            generated_ids_trimmed, 
            skip_special_tokens=True, 
            clean_up_tokenization_spaces=False
        )[0]


class MiniCPMWrapper(ModelWrapper):
    """Wrapper pour MiniCPM-Llama3-V-2.5 avec adaptateurs HTR ABBR/NOT_ABBR."""
    
    def __init__(self, mode: str = "NOT_ABBR"):
        """
        Initialise le modèle MiniCPM.
        
        Args:
            mode: Mode de transcription ("ABBR" pour abréviations ou "NOT_ABBR")
        """
        print(f"Loading MiniCPM-Llama3-V-2.5 [Mode: {mode}]...")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from peft import PeftModel

        self.mode = mode
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        
        model_name = "openbmb/MiniCPM-Llama3-V-2_5"
        abbr_adapters = "magistermilitum/Tridis_HTR_MiniCPM_ABBR"
        not_abbr_adapters = "magistermilitum/Tridis_HTR_MiniCPM"

        # Tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Base Model avec SDPA pour performance
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, 
            trust_remote_code=True, 
            attn_implementation='sdpa', 
            cache_dir="/mnt/chahan/",
            torch_dtype=torch.bfloat16,
            device_map="auto" if self.device == "cuda" else None
        )
        
        # Chargement des adaptateurs LoRA
        self.model = PeftModel.from_pretrained(self.model, abbr_adapters, adapter_name="ABBR")
        self.model.load_adapter(not_abbr_adapters, adapter_name="NOT_ABBR")
        
        # Activation du mode choisi
        self.model.set_adapter(self.mode)
        self.model.eval()

    def transcribe(self, image: Image.Image) -> str:
        """Transcrit une image avec MiniCPM."""
        # Nettoyage mémoire (cache KV)
        if hasattr(self.model, "past_key_values"):
            self.model.past_key_values = None
        
        # Prompt spécifique avec les balises de mode
        msgs = [{
            "role": "user", 
            "content": [f"Transcribe this manuscript line in mode <{self.mode}>:", image]
        }]
        
        with torch.no_grad():
            res = self.model.chat(
                image=image, 
                msgs=msgs, 
                tokenizer=self.tokenizer, 
                max_new_tokens=128
            )
        
        # Nettoyage des balises dans la réponse
        clean_res = res.replace(f"<{self.mode}>", "").replace(f"</{self.mode}>", "").strip()
        return clean_res
