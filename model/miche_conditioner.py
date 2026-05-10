import torch
from torch import nn
from torchtyping import TensorType
import torch.nn.functional as F
from miche.encode import load_model
import os

# helper functions

def exists(val):
    return val is not None

def default(*values):
    for value in values:
        if exists(value):
            return value
    return None

# tensor helpers

def prob_mask_like(shape, prob, device):
    if prob == 1:
        return torch.ones(shape, device = device, dtype = torch.bool)
    elif prob == 0:
        return torch.zeros(shape, device = device, dtype = torch.bool)
    else:
        return torch.zeros(shape, device = device).float().uniform_(0, 1) < prob


class PointConditioner(torch.nn.Module):
    def __init__(
        self,
        *,
        dim_latent = 1024,
        model_name = 'miche',
        use_meta = False,
        meta_dim = 128,
        cond_dim = 768, # from miche
        cond_drop_prob = 0,
        freeze = True,
        new_cond_proj=True,
    ):
        super().__init__()

        if model_name == 'miche-256':
            ckpt_path = 'miche/checkpoints/shapevae-256.ckpt'
            config_path = 'miche/shapevae-256.yaml'
            self.feature_dim = 1024
            self.cond_length = 257

            self.point_encoder = load_model(ckpt_path=ckpt_path, config_path=config_path)
            self.cond_head_proj = nn.Linear(cond_dim, self.feature_dim)
            self.cond_proj = nn.Linear(cond_dim * 2, self.feature_dim)

        elif model_name in ('miche-1024', 'miche-1024-feature'):
            ckpt_path = os.environ.get('MICHE_CKPT_PATH', 'miche/checkpoints/shapevae-1024.ckpt')
            config_path = 'miche/shapevae-1024.yaml'
            self.feature_dim = 1024
            self.cond_length = 1024
            self.point_encoder = load_model(ckpt_path=ckpt_path, config_path=config_path)
            self.new_cond_proj = new_cond_proj
            if not self.new_cond_proj:
                self.cond_proj = nn.Linear(cond_dim, self.feature_dim)
            else:
                assert dim_latent is not None
                self.feature_dim = dim_latent
                self.cond_proj_new = nn.Sequential(
                    nn.Linear(cond_dim, self.feature_dim),
                    nn.GELU(),
                    nn.Linear(self.feature_dim, self.feature_dim),
                    nn.LayerNorm(self.feature_dim),
                )
            
        else:
            raise NotImplementedError

        if freeze:
            for parameter in self.point_encoder.parameters():
                parameter.requires_grad = False
        
        self.freeze = freeze
        self.use_meta = use_meta
        self.model_name = model_name
        self.dim_latent = default(dim_latent, self.feature_dim)

        if self.use_meta: 
            self.to_meta_embed = nn.Sequential(
                nn.Linear(3, meta_dim),
                nn.ReLU(),
                nn.Linear(meta_dim, meta_dim),
            )
            self.dim_latent += meta_dim


        self.cond_drop_prob = cond_drop_prob
        
        self.register_buffer('_device_param', torch.tensor(0.), persistent = False)


    @property
    def device(self):
        return next(self.buffers()).device

    def process_point_feature(self, point_feature):
        encode_feature = torch.zeros(point_feature.shape[0], self.cond_length, self.feature_dim,
                                    device=self.cond_head_proj.weight.device, dtype=self.cond_head_proj.weight.dtype)
        encode_feature[:, 0] = self.cond_head_proj(point_feature[:, 0])
        shape_latents = self.point_encoder.to_shape_latents(point_feature[:, 1:])
        encode_feature[:, 1:] = self.cond_proj(torch.cat([point_feature[:, 1:], shape_latents], dim=-1))

        return encode_feature


    def embed_pc(self, pc_normal):
        point_feature = self.point_encoder.encode_latents(pc_normal)  # [B,1024,768]
        if self.model_name == 'miche-256':
            pc_embed = self.process_point_feature(point_feature)

        elif self.model_name == 'miche-1024':
            shape_latents = self.point_encoder.to_shape_latents(point_feature)
            pc_embed = self.cond_proj(shape_latents)

        elif self.model_name == 'miche-1024-feature':
            if not self.new_cond_proj:
                pc_embed = self.cond_proj(point_feature)
            else:
                pc_embed = self.cond_proj_new(point_feature)

        return pc_embed  # [B,1024,1024]


    def forward(
        self,
        pc = None,
        meta = None,
        pc_embeds = None,
        cond_drop_prob = 0,
    ):
        if self.training:
            cond_drop_prob = default(cond_drop_prob, self.cond_drop_prob)
        else:
            assert exists(cond_drop_prob), 'when not training, cond_drop_prob must be explicitly set'

        if pc_embeds is None:
            pc_embeds = self.embed_pc(pc.to(next(self.buffers()).dtype))

        if self.use_meta:
            meta_embeds = self.to_meta_embed(meta).unsqueeze(1)
            pc_embeds = torch.cat([pc_embeds, meta_embeds], dim=-1)

        
        try:
            assert not torch.any(torch.isnan(pc_embeds)), 'NAN values in pc embedings'
        except Exception as e:
            raise ValueError(f"NAN values in pc embedings")


        mask = torch.ones(pc_embeds.shape[0], pc_embeds.shape[1], device=pc_embeds.device)

        return pc_embeds, mask



if __name__ == '__main__':
    import numpy as np

    conditioner = PointConditioner(model_name='miche-1024', freeze=False).cuda()
    conditioner = conditioner.eval()

    # Test with random point cloud
    pc_normal = torch.randn(1, 4096, 6).cuda()
    pc_embeds, mask = conditioner(
        pc=pc_normal,
        pc_embeds=None,
        cond_drop_prob=0,
    )

    assert not torch.any(torch.isnan(pc_embeds))
    print(f"Point cloud embedding shape: {pc_embeds.shape}")
