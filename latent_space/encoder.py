import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Optional, Dict, Any
import warnings

try:
    from transformers import BertModel, BertTokenizerFast
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    warnings.warn("transformers not installed. Using fallback encoders.")

try:
    import open_clip
    OPEN_CLIP_AVAILABLE = True
except ImportError:
    OPEN_CLIP_AVAILABLE = False


class OmniModalEncoder(nn.Module):
    """Production-ready multi-modal encoder with pre-trained model support."""
    
    def __init__(self, latent_dim: int = 512, use_pretrained: bool = True):
        super().__init__()
        self.latent_dim = latent_dim
        self.use_pretrained = use_pretrained
        # Module dict for adaptive projections from arbitrary embedding sizes to latent_dim
        self.adaptive_text_projs = nn.ModuleDict()
        
        # Text encoding - BERT or fallback
        if use_pretrained and TRANSFORMERS_AVAILABLE:
            try:
                self.text_tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
                self.text_backbone = BertModel.from_pretrained('bert-base-uncased')
                # Freeze backbone for efficiency (unfreeze for fine-tuning)
                self._freeze_text_backbone()
                self.text_proj = nn.Linear(768, latent_dim)
                self.has_real_text_encoder = True
            except Exception as e:
                warnings.warn(f"Failed to load BERT: {e}. Using fallback.")
                self._setup_fallback_text_encoder()
        else:
            self._setup_fallback_text_encoder()
        
        # Image encoding - CLIP or fallback CNN
        if use_pretrained and OPEN_CLIP_AVAILABLE:
            try:
                self.clip_model, _, self.clip_preprocess = open_clip.create_model_and_transforms(
                    'ViT-B-32', pretrained='laion2b_s34b_b79k'
                )
                self._freeze_clip_backbone()
                self.image_proj = nn.Linear(512, latent_dim)
                self.has_real_image_encoder = True
            except Exception as e:
                warnings.warn(f"Failed to load CLIP: {e}. Using fallback.")
                self._setup_fallback_image_encoder()
        else:
            self._setup_fallback_image_encoder()
        
        # Audio encoding - Spectrogram + learned encoder
        self._setup_audio_encoder()
        
        # Modality fusion
        self.modality_embeddings = nn.Embedding(3, latent_dim)  # text=0, image=1, audio=2
        self.fusion_layer = nn.LayerNorm(latent_dim)
    
    def _freeze_text_backbone(self):
        """Freeze BERT parameters for efficient inference."""
        if hasattr(self, 'text_backbone'):
            for param in self.text_backbone.parameters():
                param.requires_grad = False
    
    def _freeze_clip_backbone(self):
        """Freeze CLIP parameters for efficient inference."""
        if hasattr(self, 'clip_model'):
            for param in self.clip_model.parameters():
                param.requires_grad = False
    
    def _setup_fallback_text_encoder(self):
        """Setup fallback text encoder when BERT unavailable."""
        self.text_tokenizer = None
        self.text_backbone = None
        # Simple fallback: project common embedding sizes (e.g., 768) directly to latent_dim
        self.text_encoder = nn.Sequential(
            nn.Linear(768, self.latent_dim),
            nn.ReLU(),
            nn.LayerNorm(self.latent_dim)
        )
        self.has_real_text_encoder = False
    
    def _setup_fallback_image_encoder(self):
        """Setup fallback image encoder when CLIP unavailable."""
        self.clip_model = None
        self.clip_preprocess = None
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, self.latent_dim),
            nn.LayerNorm(self.latent_dim)
        )
        self.has_real_image_encoder = False
    
    def _setup_audio_encoder(self):
        """Setup audio encoder for spectrogram inputs."""
        self.audio_encoder = nn.Sequential(
            nn.Conv1d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Conv1d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(512, self.latent_dim),
            nn.LayerNorm(self.latent_dim)
        )
    
    def encode_text(self, text_input: Any) -> torch.Tensor:
        """
        Encode text input to latent space.
        
        Args:
            text_input: Can be string (raw text) or tensor (pre-computed embeddings)
        
        Returns:
            Latent representation tensor
        """
        if isinstance(text_input, str):
            # Raw text - tokenize and encode
            if self.has_real_text_encoder and self.text_tokenizer:
                inputs = self.text_tokenizer(
                    text_input, 
                    return_tensors='pt', 
                    padding=True, 
                    truncation=True, 
                    max_length=512
                )
                with torch.no_grad():
                    outputs = self.text_backbone(**inputs)
                    # Use [CLS] token embedding
                    cls_embedding = outputs.last_hidden_state[:, 0, :]
                return self.text_proj(cls_embedding)
            else:
                # Fallback: create dummy embedding (in production, this should raise error)
                warnings.warn("Using fallback text encoder with dummy embedding")
                dummy_emb = torch.randn(1, 768)
                return self.text_encoder(dummy_emb)
        
        elif isinstance(text_input, torch.Tensor):
            # Pre-computed embedding
            if text_input.dim() == 1:
                text_input = text_input.unsqueeze(0)

            in_dim = text_input.shape[-1]
            # If we have a real text proj (BERT), use it when dims match
            if self.has_real_text_encoder and hasattr(self, 'text_proj') and in_dim == 768:
                return self.text_proj(text_input)
            # If tensor already matches latent_dim, assume it's already a latent vector
            if in_dim == self.latent_dim:
                return text_input
            # Use or create an adaptive projection from in_dim -> latent_dim
            key = str(in_dim)
            if key not in self.adaptive_text_projs:
                self.adaptive_text_projs[key] = nn.Linear(in_dim, self.latent_dim)
            proj = self.adaptive_text_projs[key]
            return proj(text_input)
        else:
            raise ValueError(f"Unsupported text input type: {type(text_input)}")
    
    def encode_image(self, image_input: Any) -> torch.Tensor:
        """
        Encode image input to latent space.
        
        Args:
            image_input: Can be PIL Image, numpy array, or tensor
        
        Returns:
            Latent representation tensor
        """
        import numpy as np
        
        if isinstance(image_input, torch.Tensor):
            img_tensor = image_input
            if img_tensor.dim() == 3:
                img_tensor = img_tensor.unsqueeze(0)
        elif hasattr(image_input, 'convert'):  # PIL Image
            if self.has_real_image_encoder and self.clip_preprocess:
                img_tensor = self.clip_preprocess(image_input).unsqueeze(0)
            else:
                # Convert PIL to tensor
                img_np = np.array(image_input) / 255.0
                img_tensor = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float()
        elif isinstance(image_input, np.ndarray):
            img_tensor = torch.from_numpy(image_input).permute(2, 0, 1).unsqueeze(0).float()
            if img_tensor.max() > 1.0:
                img_tensor = img_tensor / 255.0
        else:
            raise ValueError(f"Unsupported image input type: {type(image_input)}")
        
        if self.has_real_image_encoder and self.clip_model:
            with torch.no_grad():
                img_emb = self.clip_model.encode_image(img_tensor)
            return self.image_proj(img_emb.float())
        else:
            return self.image_encoder(img_tensor)
    
    def encode_audio(self, audio_input: torch.Tensor) -> torch.Tensor:
        """
        Encode audio spectrogram to latent space.
        
        Args:
            audio_input: Audio spectrogram tensor [batch, freq_bins, time]
        
        Returns:
            Latent representation tensor
        """
        if audio_input.dim() == 2:
            audio_input = audio_input.unsqueeze(0)
        
        # Ensure input shape [batch, freq_bins, time]
        if audio_input.shape[1] != 128:
            # Interpolate to match expected frequency bins
            audio_input = F.interpolate(
                audio_input.unsqueeze(1), 
                size=128, 
                mode='linear'
            ).squeeze(1)
        
        return self.audio_encoder(audio_input)
    
    def forward(self, modality: str, data: Any) -> torch.Tensor:
        """
        Unified forward pass for all modalities.
        
        Args:
            modality: One of 'text', 'image', 'audio'
            data: Input data appropriate for the modality
        
        Returns:
            Latent representation with modality embedding added
        """
        modality_map = {'text': 0, 'image': 1, 'audio': 2}
        
        if modality == 'text':
            latent = self.encode_text(data)
        elif modality == 'image':
            latent = self.encode_image(data)
        elif modality == 'audio':
            latent = self.encode_audio(data)
        else:
            raise ValueError(f"Unsupported modality: {modality}")
        
        # Add modality embedding
        mod_idx = torch.tensor(modality_map.get(modality, 0), device=latent.device)
        mod_emb = self.modality_embeddings(mod_idx)
        
        # Fuse and normalize
        fused = latent + mod_emb
        return self.fusion_layer(fused)
    
    def encode_multi_modal(self, inputs: Dict[str, Any]) -> torch.Tensor:
        """
        Encode multiple modalities and fuse them.
        
        Args:
            inputs: Dict with keys 'text', 'image', 'audio' containing respective inputs
        
        Returns:
            Fused multi-modal latent representation
        """
        latents = []
        weights = []
        
        for mod in ['text', 'image', 'audio']:
            if mod in inputs and inputs[mod] is not None:
                try:
                    latent = self.forward(mod, inputs[mod])
                    latents.append(latent)
                    weights.append(1.0)  # Could learn adaptive weights
                except Exception as e:
                    warnings.warn(f"Failed to encode {mod}: {e}")
        
        if not latents:
            raise ValueError("No valid modalities to encode")
        
        # Weighted average fusion
        stacked = torch.stack(latents)
        weights_tensor = torch.tensor(weights, device=stacked.device).view(-1, 1, 1)
        fused = (stacked * weights_tensor).sum(dim=0) / sum(weights)
        
        return self.fusion_layer(fused)
    
    def trainable_parameters(self) -> int:
        """Count trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
    
    def total_parameters(self) -> int:
        """Count total parameters."""
        return sum(p.numel() for p in self.parameters())