import torch
from torch import nn, Tensor
from torch.nn import Module
import torch.nn.functional as F
from einops import rearrange, repeat, pack
from pytorch_custom_utils import save_load
from beartype import beartype
from beartype.typing import Union, Tuple, Callable, Optional, Any
from einops import rearrange, repeat, pack
from x_transformers import Decoder
from x_transformers.x_transformers import LayerIntermediates
from x_transformers.autoregressive_wrapper import (
    eval_decorator,
    top_k,
)
from .miche_conditioner import PointConditioner
from functools import partial
from tqdm import tqdm
from .data_utils import discretize
from collections import deque
from utils import Info, Node, TreeNode 
import numpy as np


# helper functions
def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def first(it):
    return it[0]

def divisible_by(num, den):
    return (num % den) == 0

def pad_at_dim(t, padding, dim = -1, value = 0):
    ndim = t.ndim
    right_dims = (ndim - dim - 1) if dim >= 0 else (-dim - 1)
    zeros = (0, 0) * right_dims
    return F.pad(t, (*zeros, *padding), value = value)


# main class of auto-regressive Transformer 
@save_load()
class MeshTransformer(Module):
    @beartype
    def __init__(
        self,
        *,
        dim: Union[int, Tuple[int, int]] = 1024,
        max_seq_len = 8192,
        max_level_len = 40,
        max_joint_len = 200,
        flash_attn = True,
        attn_depth = 12,
        attn_dim_head = 64,
        attn_heads = 16,
        attn_kwargs: dict = dict(
            ff_glu = True,
            num_mem_kv = 4,
            attn_qk_norm = True,
        ),
        dropout = 0.,
        num_discrete_coors = 128,
        pad_id = -1,
        conditioned_on_pc = True,
        pc_encoder_name = 'miche-1024',
        pc_encoder_freeze = True,
        new_cond_proj = True,
    ):
        super().__init__()
        self.num_discrete_coors = num_discrete_coors
        self.num_discrete_coors += 2 # 加入了 END 、END2
        self.sos_token = nn.Parameter(torch.randn(dim))
        self.eos_token_id = self.num_discrete_coors
        self.token_embed = nn.Embedding(self.num_discrete_coors + 1, dim)



        self.abs_pos_emb = nn.Embedding(max_seq_len, dim)
        self.level_pos_emb = nn.Embedding(max_level_len, dim)
        self.max_seq_len = max_seq_len
        self.max_level_len = max_level_len
        self.conditioned_on_pc = conditioned_on_pc
                
        # load point_cloud encoder
        self.conditioner = PointConditioner(model_name=pc_encoder_name, freeze=pc_encoder_freeze, new_cond_proj=new_cond_proj)
        cross_attn_dim_context = self.conditioner.dim_latent
        

        # main autoregressive attention network
        self.decoder = Decoder(
            dim = dim,
            depth = attn_depth,
            dim_head = attn_dim_head,
            heads = attn_heads,
            attn_flash = flash_attn,
            attn_dropout = 0.,
            ff_dropout = dropout,
            cross_attend = conditioned_on_pc,
            cross_attn_dim_context = cross_attn_dim_context,
            cross_attn_num_mem_kv = 4,  # needed for preventing nan when dropping out text condition
            **attn_kwargs
        )

        self.to_logits = nn.Linear(dim, self.num_discrete_coors + 1)
        self.pad_id = pad_id

    @property
    def device(self):
        return next(self.parameters()).device



    # 原始
    @eval_decorator
    @torch.no_grad()
    @beartype
    def generate(
        self,
        uid: str = None,
        prompt: Optional[Tensor] = None,
        pc: Optional[Tensor] = None,
        pc_cond_embeds: Optional[Tensor] = None,
        joint_pos_array: Optional[Tensor] = None,
        bfs_order_list: Optional[Tensor] = None,
        skl_cond_embeds: Optional[Tensor] = None,
        batch_size: Optional[int] = None,
        filter_logits_fn: Callable = top_k,
        filter_kwargs: dict = dict(),
        temperature = 1.,
        return_codes = False,
        cache_kv = True,
        max_seq_len = None,
        face_coords_to_file: Optional[Callable[[Tensor], Any]] = None,
        tqdm_position = 0,
        return_level_mask = False,
    ):
        max_seq_len = default(max_seq_len, self.max_seq_len)

        if exists(prompt):
            assert not exists(batch_size)

            prompt = rearrange(prompt, 'b ... -> b (...)')
            assert prompt.shape[-1] <= self.max_seq_len

            batch_size = prompt.shape[0]

        # encode point cloud
        if pc_cond_embeds is None:
            if self.conditioned_on_pc:
                pc_cond_embeds, pc_cond_mask = self.conditioner(
                    pc = pc,
                )



        batch_size = default(batch_size, 1)

        codes = default(prompt, torch.empty((batch_size, 0), dtype = torch.long, device = self.device)) # body joints
        curr_length = codes.shape[-1]
        
        # level_mask
        level_mask = torch.empty((batch_size, 0), dtype = torch.long, device = self.device)
        cur_level =  torch.zeros((batch_size, 1), dtype = torch.long, device = self.device)

        cache = None

        # predict tokens auto-regressively
        for i in tqdm(range(curr_length, max_seq_len), position=tqdm_position, 
                      desc=f'Process: {tqdm_position}', dynamic_ncols=True, leave=False):

            output = self.forward_on_codes(
                codes,
                level_mask,
                return_loss = False,
                return_cache = cache_kv,
                append_eos = False,
                pc_cond_embeds = pc_cond_embeds,
                pc_cond_mask = pc_cond_mask,
                cache = cache
            )

            if cache_kv:
                logits, cache = output

            else:
                logits = output

            # sample code from logits
            logits = logits[:, -1]
            filtered_logits = filter_logits_fn(logits, **filter_kwargs)
            probs = F.softmax(filtered_logits / temperature, dim = -1)
            sample = torch.multinomial(probs, 1) # [b,1]
            codes, _ = pack([codes, sample], 'b *')

            # level_mask
            level_mask, _ = pack([level_mask, cur_level], 'b *')

            # update cur_level
            cur_level[sample == self.num_discrete_coors - 1] += 1
            
            # cur_level最大值为self.max_level_len
            cur_level = torch.clamp(cur_level, 0, self.max_level_len - 1)
            
            is_eos_codes = (codes == self.eos_token_id)

            if is_eos_codes.any(dim = -1).all():
                break

        # mask out to padding anything after the first eos
        mask = is_eos_codes.float().cumsum(dim = -1) >= 1
        codes = codes.masked_fill(mask, self.pad_id)
        
        # early return of raw residual quantizer codes

        if return_codes:
            if return_level_mask:
                return codes, level_mask
            else:
                return codes

    def forward(
        self,
        *,
        codes:          Optional[Tensor] = None,
        level_mask:          Optional[Tensor] = None,
        body_joint_indices:          Optional[Tensor] = None,
        cache:          Optional[LayerIntermediates] = None,
        name:           str = None,
        **kwargs
    ):
        # convert special tokens
            
        return self.forward_on_codes(codes, level_mask, body_joint_indices, cache = cache, **kwargs)


    def forward_on_codes(
        self,
        codes = None,
        level_mask = None,
        body_joint_indices = None,
        return_loss = True,
        return_cache = False,
        append_eos = True,
        cache = None,
        pc = None,
        rig_info_path = None,
        joint_pos_array = None,
        bfs_order_list = None,
        pc_cond_embeds = None,
        skl_cond_embeds = None,
        pc_cond_mask = None,
        skl_cond_mask = None,
    ):
        # handle conditions
        attn_context_kwargs = dict()
        if self.conditioned_on_pc:
            assert exists(pc) ^ exists(pc_cond_embeds), 'point cloud should be given'

            try:
                # preprocess faces and vertices
                if not exists(pc_cond_embeds):
                    pc_cond_embeds, pc_cond_mask = self.conditioner(
                        pc = pc,
                        pc_embeds = pc_cond_embeds,
                    )
            except Exception as e:
                raise e

        cond_embeds = pc_cond_embeds
        cond_masks = None
        attn_context_kwargs = dict(
            context = cond_embeds,
            context_mask = cond_masks,
        )
        # take care of codes that may be flattened

        if codes.ndim > 2:
            codes = rearrange(codes, 'b ... -> b (...)')
        

        # get some variable

        batch, seq_len, device = *codes.shape, codes.device

        assert seq_len <= self.max_seq_len, \
            f'received codes of length {seq_len} but needs to be less than {self.max_seq_len}'

        # auto append eos token

        if append_eos:
            assert exists(codes)

            code_lens = ((codes == self.pad_id).cumsum(dim = -1) == 0).sum(dim = -1)

            codes = F.pad(codes, (0, 1), value = self.pad_id)  # value=-1     

            batch_arange = torch.arange(batch, device = device)

            batch_arange = rearrange(batch_arange, '... -> ... 1')
            code_lens = rearrange(code_lens, '... -> ... 1')

            codes[batch_arange, code_lens] = self.eos_token_id

            # 把body_joint_indices的变成self.pad_id，这样label中这些也变成self.pad_id，最后就不会计算loss
            # if body_joint_indices is not None:
            #     codes[batch_arange, body_joint_indices] = self.pad_id


        # if returning loss, save the labels for cross entropy

        if return_loss:
            assert seq_len > 0
            codes, labels = codes[:, :-1], codes   

        # token embed

        codes = codes.masked_fill(codes == self.pad_id, 0)   # 这里把self.pad_id变成0只是为了token_embed的时候不报错，因为token_embed输入不能是负数，后面loss这些都会mask掉，所以不会影响
        codes = self.token_embed(codes)

        # codebook embed + absolute positions

        seq_arange = torch.arange(codes.shape[-2], device = device)
        codes = codes + self.abs_pos_emb(seq_arange)

        # + level positions

        level_mask = level_mask.masked_fill(level_mask == self.pad_id, 0)   # 这里把self.pad_id变成0只是为了token_embed的时候不报错，因为level_pos_emb输入不能是负数，后面loss这些都会mask掉，所以不会影响
        level_indices = level_mask # 将层级掩码转为整数类型
        level_pos_embeds = self.level_pos_emb(level_indices)  # 一次获取所有层级嵌入 [batch, seq_len, dim]
        codes += level_pos_embeds 

        # auto prepend sos token

        sos = repeat(self.sos_token, 'd -> b d', b = batch)
        codes, _ = pack([sos, codes], 'b * d')

        # attention

        attended, intermediates_with_cache = self.decoder(
            codes,
            cache = cache,
            return_hiddens = True,
            **attn_context_kwargs
        )
        # logits

        logits = self.to_logits(attended)

        if not return_loss:
            if not return_cache:
                return logits

            return logits, intermediates_with_cache

        # loss

        ce_loss = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            labels,
            ignore_index = self.pad_id
        )

        return ce_loss
