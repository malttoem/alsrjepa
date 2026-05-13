import torch
import torch.nn as nn

class OmniModalEncoder(nn.Module):
    def __init__(self, latent_dim=512):
        super().__init__()
        self.latent_dim = latent_dim
        # Placeholders for different modalities
        self.text_encoder = nn.Linear(768, latent_dim)  # BERT-like
        self.image_encoder = nn.Conv2d(3, latent_dim, kernel_size=3)  # CNN
        self.audio_encoder = nn.Linear(128, latent_dim)  # Spectrogram

    def encode_text(self, text_emb):
        return self.text_encoder(text_emb)

    def encode_image(self, image):
        return self.image_encoder(image).flatten()

    def encode_audio(self, audio_emb):
        return self.audio_encoder(audio_emb)

    def forward(self, modality, data):
        if modality == 'text':
            return self.encode_text(data)
        elif modality == 'image':
            return self.encode_image(data)
        elif modality == 'audio':
            return self.encode_audio(data)
        else:
            raise ValueError("Modalidade não suportada")