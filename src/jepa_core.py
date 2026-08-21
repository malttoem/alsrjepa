import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class JEPABlock(nn.Module):
    """Bloco Transformer simplificado para o encoder do JEPA."""
    def __init__(self, dim, num_heads=8):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, num_heads, batch_first=True)
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Linear(dim * 4, dim)
        )
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x), self.ln1(x), self.ln1(x), need_weights=False)[0]
        x = x + self.mlp(self.ln2(x))
        return x

class RealJEPA(nn.Module):
    """
    Implementação real do Joint Embedding Predictive Architecture.
    - Context Encoder: Aprende com gradiente.
    - Target Encoder: Atualizado via EMA (sem gradiente).
    - Predictor: Tenta adivinhar o Target no espaço latente.
    """
    def __init__(self, patch_dim=768, latent_dim=512, depth=4, ema_rate=0.99):
        super().__init__()
        self.ema_rate = ema_rate
        
        # Encoders (ViT-like)
        self.context_encoder = nn.Sequential(*[JEPABlock(patch_dim) for _ in range(depth)])
        self.target_encoder = copy.deepcopy(self.context_encoder)
        
        # Congela o Target Encoder (ele não recebe backprop)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
            
        # Predictor (mapeia contexto para o espaço do target)
        self.predictor = nn.Sequential(
            nn.Linear(patch_dim, latent_dim), nn.GELU(), nn.Linear(latent_dim, patch_dim)
        )
        self.proj = nn.Linear(patch_dim, latent_dim) # Projeção final para o espaço latente unificado

    def forward(self, x_context, x_target_masked):
        """
        x_context: Patches visíveis da imagem/vídeo.
        x_target_masked: Patches ocultos que queremos prever.
        """
        # 1. Forward pass do Contexto (com gradiente)
        z_context = self.context_encoder(x_context)
        z_pred = self.predictor(z_context)
        
        # 2. Forward pass do Target (sem gradiente, apenas inferência)
        with torch.no_grad():
            z_target = self.target_encoder(x_target_masked)
            
        # 3. Perda L2 no Espaço Latente (O coração do JEPA)
        # O modelo é punido se a predição não bater com a representação abstrata do target
        loss = F.mse_loss(z_pred, z_target.detach())
        
        # Retorna o embedding unificado do contexto para o resto do sistema (Agentes, MCTS)
        return self.proj(z_context.mean(dim=1)), loss

    @torch.no_grad()
    def update_target_encoder(self):
        """Atualiza o Target Encoder usando EMA para evitar colapso de representação."""
        for p_context, p_target in zip(self.context_encoder.parameters(), self.target_encoder.parameters()):
            p_target.data.mul_(self.ema_rate).add_(p_context.data, alpha=1.0 - self.ema_rate)
