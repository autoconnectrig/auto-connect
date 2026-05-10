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

def stable_log_softmax(logits, dim=-1):
    max_logits = torch.max(logits, dim=dim, keepdim=True).values
    stable_logits = logits - max_logits
    logsumexp = torch.logsumexp(stable_logits, dim=dim, keepdim=True)
    return stable_logits - logsumexp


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
    ):
        super().__init__()
        num_discrete_coors += 2 # 加入了 END 、END2
        self.sos_token = nn.Parameter(torch.randn(dim))
        self.eos_token_id = num_discrete_coors
        self.token_embed = nn.Embedding(num_discrete_coors + 1, dim)



        self.abs_pos_emb = nn.Embedding(max_seq_len, dim)
        self.level_pos_emb = nn.Embedding(max_level_len, dim)
        self.max_seq_len = max_seq_len
        self.max_level_len = max_level_len
        self.conditioned_on_pc = conditioned_on_pc
                
        # load point_cloud encoder
        self.conditioner = PointConditioner(model_name=pc_encoder_name, freeze=pc_encoder_freeze)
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

        self.to_logits = nn.Linear(dim, num_discrete_coors + 1)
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
        cond_embeds: Optional[Tensor] = None,
        batch_size: Optional[int] = None,
        filter_logits_fn: Callable = top_k,
        filter_kwargs: dict = dict(),
        temperature = 1.,
        return_codes = False,
        cache_kv = True,
        max_seq_len = None,
        face_coords_to_file: Optional[Callable[[Tensor], Any]] = None,
        tqdm_position = 0,
    ):
        max_seq_len = default(max_seq_len, self.max_seq_len)

        if exists(prompt):
            assert not exists(batch_size)

            prompt = rearrange(prompt, 'b ... -> b (...)')
            assert prompt.shape[-1] <= self.max_seq_len

            batch_size = prompt.shape[0]

        # encode point cloud
        if cond_embeds is None:
            if self.conditioned_on_pc:
                cond_embeds = self.conditioner(pc = pc)

        batch_size = default(batch_size, 1)

        codes = default(prompt, torch.empty((batch_size, 0), dtype = torch.long, device = self.device)) # body joints
        curr_length = codes.shape[-1]
        
        # level_mask
        level_mask = torch.empty((batch_size, 0), dtype = torch.long, device = self.device)
        cur_level = 0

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
                cond_embeds = cond_embeds,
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
            sample = torch.multinomial(probs, 1)
            codes, _ = pack([codes, sample], 'b *')

            # level_mask
            cur_level_tensor = torch.full((batch_size, 1), cur_level, dtype=torch.long, device=self.device)
            level_mask, _ = pack([level_mask, cur_level_tensor], 'b *')

            
            if sample == 129:
                cur_level += 1
                
            is_eos_codes = (codes == self.eos_token_id)

            if is_eos_codes.any(dim = -1).all():
                break

        # mask out to padding anything after the first eos
        mask = is_eos_codes.float().cumsum(dim = -1) >= 1
        codes = codes.masked_fill(mask, self.pad_id)
        
        # early return of raw residual quantizer codes

        if return_codes:
            return codes

    # DPO loss
    def cal_rl_loss(self, policy_logp_pos, policy_logp_neg, reference_logp_pos, reference_logp_neg, rl_beta, rl_label_smooth, loss_type='dpo'):

        pos_logratios = policy_logp_pos - reference_logp_pos
        neg_logratios = policy_logp_neg - reference_logp_neg

        logits = pos_logratios - neg_logratios  # also known as h_{\pi_\theta}^{y_w,y_l}

        if loss_type == 'dpo':
            # DPO 损失计算
            losses = - F.logsigmoid(rl_beta * logits) * (1 - rl_label_smooth) - F.logsigmoid(
                -rl_beta * logits) * rl_label_smooth
        elif loss_type == 'kto':
            chosen_KL = (policy_logp_pos -
                         reference_logp_pos).mean().clamp(min=0)
            rejected_KL = (policy_logp_neg -
                           reference_logp_neg).mean().clamp(min=0)

            chosen_logratios = policy_logp_pos - reference_logp_pos
            rejected_logratios = policy_logp_neg - reference_logp_neg

            losses = torch.cat(
                (
                    1 - F.sigmoid(rl_beta *
                                  (chosen_logratios - rejected_KL)),
                    1 - F.sigmoid(rl_beta *
                                  (chosen_KL - rejected_logratios)),
                ),
                0,
            )
            losses = losses.mean()
        losses = losses.mean()
        chosen_rewards = rl_beta * (policy_logp_pos - reference_logp_pos).detach().mean()
        rejected_rewards = rl_beta * (policy_logp_neg - reference_logp_neg).detach().mean()

        return losses, chosen_rewards, rejected_rewards
    
    def forward(
        self,
        *,
        codes_pos: Optional[Tensor] = None,
        codes_neg: Optional[Tensor] = None,
        codes_gt: Optional[Tensor] = None,
        level_mask_pog:          Optional[Tensor] = None,
        level_mask_neg:          Optional[Tensor] = None,
        level_mask_gt:          Optional[Tensor] = None,
        cache:          Optional[LayerIntermediates] = None,
        return_RL_loss = False,
        ref_logps_pos = None,
        ref_logps_neg = None,
        rl_beta = 0.5,
        rl_label_smooth = 1,
        loss_type = 'dpo',
        **kwargs
    ):
        # convert special tokens
        if return_RL_loss:
            policy_log_pos = self.forward_on_codes(codes_pos, level_mask_pog, cache=cache, **kwargs)
            policy_log_neg = self.forward_on_codes(codes_neg, level_mask_neg, cache=cache, **kwargs)
            ce_loss = self.forward_on_codes(codes_gt, level_mask_gt, cache=cache,addition_sft_loss=True,**kwargs)
            
            
            rl_loss, chosen_rewards, rejected_rewards = self.cal_rl_loss(policy_log_pos,
                                                                         policy_log_neg,
                                                                         ref_logps_pos,
                                                                         ref_logps_neg,
                                                                         rl_beta,
                                                                         rl_label_smooth,
                                                                         loss_type)
            # return rl_loss, chosen_rewards, rejected_rewards

            return rl_loss, ce_loss, chosen_rewards, rejected_rewards
        else:
            ref_logp_pos = self.forward_on_codes(codes_pos, level_mask_pog, cache=cache, **kwargs)
            ref_logp_neg = self.forward_on_codes(codes_neg, level_mask_neg,cache=cache, **kwargs)
            return ref_logp_pos, ref_logp_neg
            


    def forward_on_codes(
        self,
        codes = None,
        level_mask = None,
        return_loss = True,
        return_cache = False,
        append_eos = True,
        cache = None,
        pc = None,
        cond_embeds = None,
        return_RL_logps=False,
        name = None,
        addition_sft_loss = False,
        **kwargs,
    ):
        # handle conditions
        attn_context_kwargs = dict()
        if self.conditioned_on_pc:
            assert exists(pc) ^ exists(cond_embeds), 'point cloud should be given'
            # preprocess faces and vertices
            if not exists(cond_embeds):
                cond_embeds = self.conditioner(
                    pc = pc,
                    pc_embeds = cond_embeds,
                )
            
            attn_context_kwargs = dict(
                context = cond_embeds,
                context_mask = None,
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
            
        # if returning loss, save the labels for cross entropy

        
        if return_loss:
            assert seq_len > 0
            codes, labels = codes[:, :-1], codes 
            labels = labels.clone().long()  

        codes = codes.masked_fill(codes == self.pad_id, 0)   # 这里把self.pad_id变成0只是为了token_embed的时候不报错，因为token_embed输入不能是负数，后面loss这些都会mask掉，所以不会影响

        # token embed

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
        
        # if return_RL_logps:
        #     stable_logps = stable_log_softmax(logits, dim=-1)
        #     # ignore掉 labels为-1的部份，再取均值
        #     mask = labels != -1
        #     labels = labels.masked_fill(labels == self.pad_id, 0)
        #     per_token_logps = torch.gather(stable_logps, dim=2, index=labels.unsqueeze(2)).squeeze(2) 
        #     per_token_logps = (per_token_logps * mask).sum(-1) / mask.sum(-1)
        #     return per_token_logps

        if return_RL_logps and not addition_sft_loss:
            stable_logps = stable_log_softmax(logits, dim=-1)
            per_token_logps = torch.gather(stable_logps, dim=2, index=labels.unsqueeze(2)).squeeze(2).sum(-1)   #这里 改成.sum(-1)试试
            return per_token_logps

        ce_loss = F.cross_entropy(
            rearrange(logits, 'b n c -> b c n'),
            labels,
            ignore_index = self.pad_id
        )

        return ce_loss
