import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models import ResNet50_Weights
import torchvision.transforms as transforms
from PIL import Image
from transformers import CLIPProcessor, CLIPModel
from typing import Union, Tuple
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
logger.info(f"Using device: {device}")

class EmbedderBase:
    """Lớp cơ sở cho các bộ nhúng ảnh"""
    
    def __init__(self):
        self.model = None
        self.preprocess = None
        self.device = device
    
    def embed(self, image_path: str) -> torch.Tensor:
        """Trích xuất vector nhúng cho một ảnh"""
        raise NotImplementedError
    
    def batch_embed(self, image_paths: list) -> torch.Tensor:
        """Trích xuất vector nhúng cho nhiều ảnh"""
        embeddings = []
        for img_path in image_paths:
            emb = self.embed(img_path)
            embeddings.append(emb)
        return torch.cat(embeddings, dim=0)
    
    def _load_image(self, image_path: str) -> Image.Image:
        """Tải và kiểm tra ảnh hợp lệ"""
        try:
            if not Path(image_path).exists():
                raise FileNotFoundError(f"Image not found: {image_path}")
            img = Image.open(image_path).convert("RGB")
            return img
        except Exception as e:
            logger.error(f"Failed to load image {image_path}: {e}")
            raise

class ResNetEmbedder(EmbedderBase):
    """Bộ nhúng ảnh ResNet50"""
    
    def __init__(self, model_name: str = "resnet101"):
        super().__init__()
        logger.info(f"Loading {model_name}...")
        self.model = models.resnet101(weights=ResNet50_Weights.DEFAULT)
        self.model.fc = nn.Identity()
        self.model = self.model.to(self.device).eval()
        
        self.preprocess = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
        logger.info("ResNet50 loaded successfully")
    
    def embed(self, image_path: str) -> torch.Tensor:
        """Trích xuất vector nhúng từ ảnh"""
        img = self._load_image(image_path)
        x = self.preprocess(img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            emb = self.model(x)
        
        return F.normalize(emb, p=2, dim=1)

class CLIPEmbedder(EmbedderBase):
    """Bộ nhúng ảnh CLIP (dùng transformers)"""
    
    def __init__(self, model_name: str = "openai/clip-vit-base-patch32"):
        super().__init__()
        logger.info(f"Loading CLIP {model_name}...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        logger.info(f"CLIP {model_name} loaded successfully")
    
    def embed(self, image_path: str) -> torch.Tensor:
        """Trích xuất vector nhúng từ ảnh"""
        img = self._load_image(image_path)
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.no_grad():
            emb = self.model.get_image_features(pixel_values=pixel_values)

        return emb / emb.norm(dim=-1, keepdim=True)

_embedders = {}

class Vision_TransformerEmbedder(EmbedderBase):
    """Bộ nhúng ảnh Vision Transformer (ViT)"""
    
    def __init__(self, model_name: str = "google/vit-base-patch16-224"):
        super().__init__()
        logger.info(f"Loading ViT {model_name}...")
        self.model = CLIPModel.from_pretrained(model_name).to(self.device)
        self.processor = CLIPProcessor.from_pretrained(model_name)
        self.model.eval()
        logger.info(f"ViT {model_name} loaded successfully")
    
    def embed(self, image_path: str) -> torch.Tensor:
        """Trích xuất vector nhúng từ ảnh"""
        img = self._load_image(image_path)
        inputs = self.processor(images=img, return_tensors="pt")
        pixel_values = inputs["pixel_values"].to(self.device)

        with torch.no_grad():
            emb = self.model.get_image_features(pixel_values=pixel_values)

        return emb / emb.norm(dim=-1, keepdim=True)

def get_embedder(model_type: str) -> EmbedderBase:
    if model_type not in _embedders:
        if model_type == "resnet50":
            _embedders[model_type] = ResNetEmbedder()
        elif model_type == "clip":
            _embedders[model_type] = CLIPEmbedder()
        elif model_type == "vit":
            _embedders[model_type] = Vision_TransformerEmbedder()
        else:
            raise ValueError(f"Unknown model: {model_type}")
    return _embedders[model_type]

if __name__ == "__main__":
    

    test_image = "test1.jpg"  
        
        # Kiểm tra ResNet
    try:
            print("Testing ResNet50...")
            resnet_emb = get_embedder("resnet50")
            emb = resnet_emb.embed(test_image)
            print(f"ResNet embedding shape: {emb.shape}\n")
    except Exception as e:
            print(f"ResNet failed: {e}\n")
        
        # Kiểm tra CLIP
    try:
            print("Testing CLIP...")
            clip_emb = get_embedder("clip")
            emb = clip_emb.embed(test_image)
            print(f"CLIP embedding shape: {emb.shape}\n")
    except Exception as e:
            print(f"CLIP failed: {e}\n")
    try:
        print("Testing ViT...")
        vit_emb = get_embedder("vit")
        emb = vit_emb.embed(test_image)
        print(f"ViT embedding shape: {emb.shape}\n")
    except Exception as e:
      print(f" ViT failed: {e}\n")
    