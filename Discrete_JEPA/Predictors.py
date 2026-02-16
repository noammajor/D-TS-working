import torch
import torch.nn as nn
import numpy as np
import math
from Discrete_JEPA.VQ import *
from mask_util import *
from utils.modules import *
from pos_embeder import PosEmbeder

class DiscreteJEPAPredictor(nn.Module):
    def __init__(
        self,
        num_patches,
        num_semantic_tokens,
        embed_dim,
        predictor_embed_dim,
        nhead,
        num_layers,
        config,
    ):
        super().__init__()
        self.num_patches = num_patches
        self.num_semantic_tokens = num_semantic_tokens
        self.predictor_embed = nn.Linear(embed_dim, predictor_embed_dim)
        self.semantic_embed = nn.Linear(embed_dim // 4, predictor_embed_dim)
        self.proj_patch = nn.Sequential(
            nn.Linear(predictor_embed_dim, predictor_embed_dim),
            nn.GELU(),
            nn.Linear(predictor_embed_dim, embed_dim)
        )
        self.proj_s2P= nn.Sequential(
            nn.Linear(predictor_embed_dim, predictor_embed_dim),
            nn.GELU(),
            nn.Linear(predictor_embed_dim, embed_dim) # Project back to Encoder space
        )
        
        self.proj_semantic= nn.Sequential(
            nn.Linear(predictor_embed_dim, predictor_embed_dim),
            nn.GELU(),
            nn.Linear(predictor_embed_dim, embed_dim) # Project back to Encoder space
        )
        self.pos_embed_layer = PosEmbeder(dim=embed_dim, num_patches=num_patches) 
        self.mask_token = nn.Parameter(torch.zeros(1, 1, predictor_embed_dim))
        self.h = config['horizon_t']
        #self.blocks = nn.ModuleList([
        #    Block(dim=predictor_embed_dim, num_heads=nhead) for _ in range(num_layers)
        #])
        self.predictor_blocks = nn.ModuleList(
            [
                Block(
                    dim=predictor_embed_dim,
                    num_heads=nhead,
                    mlp_ratio=config["mlp_ratio"],
                    qkv_bias=config["qkv_bias"],
                    qk_scale=config["qk_scale"],
                    drop=config["drop_rate"],
                    attn_drop=config["attn_drop_rate"],
                    act_layer=nn.GELU,
                    norm_layer=nn.LayerNorm,
                )
                for i in range(num_layers)
            ]
        )
        self.norm = nn.LayerNorm(predictor_embed_dim)
        self.semantic_query = nn.Parameter(torch.randn(1, num_semantic_tokens, predictor_embed_dim))

    def forward(self, x_input, target_mask=None, task='P2P', target_start_idx=None):
        """
        x_input: can be z_s_discrete or z_p depending on the task [cite: 133, 134]
        target_mask: Boolean mask of shape [B, num_patches] for target regions M [cite: 107]
        """
        B, N, D = x_input.shape
        device = x_input.device
        x = self.predictor_embed(x_input)

#used for forecasting - we need to create positional encoding (expand)
        if task == 'S2P' or task == 'P2P':
            if target_mask is None:
                if target_start_idx is not None:
                    start_idx = target_start_idx
                    end_idx = target_start_idx + self.h
                else:
                    start_idx = self.num_patches - self.h
                    end_idx = self.num_patches
                target_pos_embed = self.pos_embed_layer.compute_range(start_idx, end_idx, device)
                target_pos_embed = target_pos_embed.expand(B, -1, -1)
                pred_tokens = self.mask_token.expand(B, self.h, -1) + target_pos_embed
                x = torch.cat([x, pred_tokens], dim=1)
            else:
                effective_mask = target_mask.to(device)
                target_mask = target_mask.to(device)
                B_orig = target_mask.shape[0]
                F = B // B_orig

                if F > 1:
                    effective_mask = target_mask.unsqueeze(1).repeat(1, F, 1).view(B, -1)
                else:
                    effective_mask = target_mask
                mask_idx = effective_mask.unsqueeze(-1).expand(-1, -1, x.size(-1))
                full_pos_table = self.pos_embed_layer.pos_embed.expand(B, -1, -1)
                target_pos_embed = torch.gather(full_pos_table, dim=1, index=mask_idx)
                pred_tokens = self.mask_token + target_pos_embed
                x = torch.cat([x, pred_tokens], dim=1)
        if task == 'P2S':
            semantic_queries = self.semantic_query.expand(B, -1, -1)
            x = torch.cat([x, semantic_queries], dim=1)
        for block in self.predictor_blocks:
            x = block(x)
        x = self.norm(x)

        if task == 'P2P':
            out = x[:, -target_pos_embed.size(1):, :]
            return self.proj_patch(out)
        elif task == 'S2P':
            out = x[:, -target_pos_embed.size(1):, :]
            return self.proj_s2P(out)
        elif task == 'P2S':
            out = x[:, -self.num_semantic_tokens:, :]
            return self.proj_semantic(out)