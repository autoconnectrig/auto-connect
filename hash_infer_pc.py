import random
from functools import partial
import yaml
import torch
import os
import argparse
from utils import custom_collate
from torch.utils.data import DataLoader
from x_transformers.autoregressive_wrapper import top_p, top_k
from accelerate import Accelerator
from accelerate.utils import DistributedDataParallelKwargs
import numpy as np
from model.hashmesh import MeshTransformer
from data.rignet import RigNetDataset
from data.magic import MagicDataset
import time

from utils import *

def joint_filter(logits, k = 50, p=0.95):
    logits = top_k(logits, k = k)
    logits = top_p(logits, thres = p)
    return logits

def dequantize_verts(verts, n_bits=7, add_noise=False):
    """Convert quantized vertices to floats."""
    scale = 0.5 #1.0
    min_range = -scale
    max_range = scale
    range_quantize = 2**n_bits - 1
    verts = verts.astype("float32")
    verts = verts * (max_range - min_range) / range_quantize + min_range
    if add_noise:
        verts += np.random.uniform(size=verts.shape) * (1 / range_quantize)
    return verts

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='config/hashmesh_pc_h20_ft_encoder_skelton.yaml')
    parser.add_argument('--model_path', type=str, default=None)
    parser.add_argument('--lora_model_path', type=str, default=None)
    parser.add_argument('--output_path', type=str, default='output')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--num_repetition', type=int, default=1)
    parser.add_argument('--face_num', type=int, default=2000)
    parser.add_argument('--quad_dominant', type=float, default=0.95)
    parser.add_argument('--max_seq_len', type=int, default=600)
    parser.add_argument('--sample_num', type=int, default=1)
    parser.add_argument('--temperature', type=float, default=1)
    parser.add_argument('--dataset', type=str, default='hunyuan')
    parser.add_argument('--condition', type=str, default='pc')
    parser.add_argument('--cond_scale', type=float, default=1.0)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--post_process', type=bool, default=False)
    parser.add_argument('--lora_scale', type=float, default=0.7)
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--save_gt', type=bool, default=False)
    # parser.add_argument('--no_gt', )
    args = parser.parse_args()

    # np.random.seed(args.seed)
    # torch.manual_seed(args.seed)


    with open(args.config, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)

    model =  MeshTransformer(
        dim = config['dim'],
        attn_depth = config['depth'],
        max_seq_len = config['max_seq_len'],
        max_level_len = config['max_level_len'],
        dropout = config['dropout'],
        num_discrete_coors= 2**int(config['quant_bit']),
        conditioned_on_pc = config['conditioned_on_pc'],
        pc_encoder_name = config['pc_encoder_name'],
        pc_encoder_freeze = config['pc_encoder_freeze'],
        new_cond_proj = config.get('new_cond_proj', True),
    )
    sd = torch.load(args.model_path, map_location=torch.device("cpu"))
    model.load_state_dict(sd["model"], strict=False)
    model = model.eval()
    os.makedirs(args.output_path, exist_ok=True)

    num_params = sum([param.nelement() for param in model.decoder.parameters()])
    print('Number of parameters: %.2f M' % (num_params / 1e6))


    if 'rignet' in args.config:
        val_dataset = RigNetDataset(config, split='test')
    else:
        val_dataset = MagicDataset(config, split='test')


    dataloader = DataLoader(
        val_dataset,
        batch_size = args.batch_size,
        shuffle = False,
        drop_last = False,
        collate_fn = partial(custom_collate, pad_id=-1)
    )

    # accelerate inference
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    accelerator = Accelerator(
        mixed_precision="bf16",
        project_dir=args.output_path,
        kwargs_handlers=[kwargs]
    )
    cuda_device_idx = accelerator.device.index
    print('cuda_device_idx', cuda_device_idx)
    if accelerator.state.num_processes > 1:
        model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(model)

    dummy_optimizer = torch.optim.AdamW(model.parameters(), lr=0)  # 学习率设为0

    dataloader, model, _ = accelerator.prepare(dataloader, model, dummy_optimizer)


    error_log_path = os.path.join(args.output_path, "generation_errors.txt")
    all_time = []
    # with accelerator.autocast():
    with torch.no_grad():
        if accelerator.state.num_processes > 1:
            model = model.module
        model = model.half()
        chamfer_data = []
        for it, data in enumerate(dataloader):
            uid = data['name'][0]
            out_file_name = f'{args.output_path}/{uid}_rep_9_rig.txt'
            print(uid)
            if os.path.exists(out_file_name):
                continue
            # rig_info_path = data['rig_info_path'][0]
            # rig_info = Info(filename=rig_info_path)
            if args.num_repetition > 1:
                data['pc'] = torch.cat([data['pc']] * args.num_repetition, dim=0)
            if args.condition == 'pc':
                t1 = time.time()
                codes = model.generate(
                    uid = uid,
                    batch_size = args.batch_size * args.num_repetition,
                    temperature = args.temperature,
                    pc = data['pc'].cuda().half(),
                    joint_pos_array = data['joint_pos_array'].cuda().half() if 'joint_pos_array' in data else None,
                    bfs_order_list = data['bfs_order_list'].cuda() if 'bfs_order_list' in data else None,
                    filter_logits_fn = joint_filter,
                    filter_kwargs = dict(k=50, p=0.95),
                    return_codes=True,
                )
                t2 = time.time()
                all_time.append(t2-t1)
            out_file_name = f'{args.output_path}/{uid}_rep_9_rig.txt'
            if os.path.exists(out_file_name):
                continue
            # seq = flatten_to_sequence_bfs(rig_info.root)
            # gt_reward = sequence_to_reward(seq)
            # if args.save_gt:
            #     # gt_score = calculate_all_score(seq, gt_reward)
            #     joints = sequence_to_tree(seq, n_bits=8, filename=f'{args.output_path}/{uid}_rep_9_rig.txt', save_seq=True, pred_score=None)  # gt

            for i in range(args.num_repetition):
                # out_file_name = f'{args.output_path}/{uid}_rep_{i}_rig.txt' if args.num_repetition > 1 else f'{args.output_path}/{uid}_rig.txt' 
                # if os.path.exists(out_file_name):
                #     continue
                if len(codes) != args.num_repetition:
                    continue
                code = codes[i]
                code = code[code != model.pad_id].cpu().numpy()
                code = code[:len(code)//3*3]

                try:
                    if args.num_repetition > 1:
                        # pred_score = calculate_all_score(code, gt_reward)
                        pred_score = None
                        joints = sequence_to_tree(code, n_bits=8, filename=f'{args.output_path}/{uid}_rep_{i}.txt', save_seq=True, pred_score=pred_score)
                    else:
                        joints = sequence_to_tree(code, n_bits=8,filename=f'{args.output_path}/{uid}.txt', save_seq=False)
                except Exception as e:
                    print(f"skip {out_file_name}")
                    # 记录到错误日志（追加模式）
                    with open(error_log_path, "a", encoding="utf-8") as error_log:
                        error_log.write(f"{uid}\t{out_file_name}\t{str(e)}\n")
                    continue

            print('saved at:', args.output_path)

        print(all_time)
        print(len(all_time))
        print(sum(all_time)/len(all_time))
