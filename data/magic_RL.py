import os
import sys
current_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, current_dir)
import torch
from torch.utils.data import Dataset
import json
import numpy as np
import yaml

from PIL import Image
from torchvision import transforms as T
from utils import Info
import trimesh
from utils import *
from lbs import lbs

def read_json(file_path):
    with open(file_path, 'r') as file:
        data = json.load(file)
    return data


class MagicDataset(Dataset):
    def __init__(self, config):
        self.config = config
        # normalized rig_info_path
        self.rig_info_dir = config['rig_info_dir']
        # normalized obj_path
        self.mesh_dir = config['obj_dir']

        self.max_seq_len = config['max_seq_len']
        self.max_level_len = config['max_level_len']
        self.pc_num = config['pc_num']

        self.dataset = self.load_dataset(config['json_path'])

        print("dataset size %d" % len(self))


    def load_dataset(self, json_path):
        data = read_json(json_path)
        model_list = []
        for pairs in data.values():
            for pair in pairs:
                model_list.append(pair)
        return model_list

    def sample_pc(self, mesh_path, pc_num,with_normal=True):

        mesh = trimesh.load(mesh_path, force='mesh', process=False)

        vertices = mesh.vertices
        faces = mesh.faces
        if not with_normal:
            points, _ = mesh.sample(pc_num, return_index=True)
            return points

        points, face_idx = mesh.sample(50000, return_index=True)
        normals = mesh.face_normals[face_idx]

        pc_normal = np.concatenate([points, normals], axis=-1, dtype=np.float16)

        # random sample point cloud
        ind = np.random.choice(pc_normal.shape[0], pc_num, replace=False)
        pc_normal = pc_normal[ind]
        
        return pc_normal

    
    def _get_rig_codes(self, rig_name):
        rig_info_path = self._get_rig_path(rig_name)
        rig_info = Info(filename=rig_info_path)
        codes = flatten_to_sequence_bfs(rig_info.root)  
        level_mask, total_levels = get_level_info_from_sequence(codes)  
        return codes, level_mask, total_levels
    
    
    
    def get_sample(self, index):
        '''
        "file_good": "f91180d6-ab1a-5d9f-9e76-a1700a16de6d_rep_2_rig.txt",
        "file_bad": "f91180d6-ab1a-5d9f-9e76-a1700a16de6d_rep_0_rig.txt",
        "metrics": {
            "J2J_score": {
                "good": "0.908%",
                "bad": "0.572%",
                "absolute_diff": "0.336%"
            },
            "J2J": {
                "good": "0.009%",
                "bad": "0.043%",
                "absolute_diff": "0.034%"
            },
            "J2B_score": {
                "good": "0.914%",
                "bad": "0.625%",
                "absolute_diff": "0.288%"
            },
            "J2B": {
                "good": "0.009%",
                "bad": "0.037%",
                "absolute_diff": "0.029%"
            },
            "B2B_score": {
                "good": "0.950%",
                "bad": "0.797%",
                "absolute_diff": "0.152%"
            },
            "B2B": {
                "good": "0.005%",
                "bad": "0.020%",
                "absolute_diff": "0.015%"
            },
            "TED_score": {
                "good": "1.000%",
                "bad": "1.000%",
                "absolute_diff": "0.000%"
            },
            "HJS_score": {
                "good": "1.000%",
                "bad": "1.000%",
                "absolute_diff": "0.000%"
            },
            "Total_score": {
                "good": "4.771%",
                "bad": "3.995%",
                "absolute_diff": "0.777%"
            }
        }
        '''
        pos_rig_name = self.dataset[index]['file_good']
        neg_rig_name = self.dataset[index]['file_bad']
        gt_rig_name = self.dataset[index]['file_good'].split('_')[0] + '_rep_9_rig.txt'
        
        mesh_name = pos_rig_name.split('_')[0]+'.obj'
        mesh_path = self._get_mesh_path(mesh_name)   
        
        pos_codes, pos_level_mask, pos_total_levels = self._get_rig_codes(pos_rig_name)
        neg_codes, neg_level_mask, neg_total_levels = self._get_rig_codes(neg_rig_name)
        gt_codes, gt_level_mask, gt_total_levels = self._get_rig_codes(gt_rig_name)
        
        good_reward = self.dataset[index]['metrics']['Total_score']['good']
        good_reward = float(good_reward.replace('%',''))
        bad_reward = self.dataset[index]['metrics']['Total_score']['bad']
        bad_reward = float(bad_reward.replace('%',''))
        
        
        pc_normal = self.sample_pc(mesh_path, self.pc_num)
        
        data = {}
        data['codes_pos'] = torch.LongTensor(pos_codes)
        data['codes_neg'] = torch.LongTensor(neg_codes)
        data['codes_gt'] = torch.LongTensor(gt_codes)
        data['level_mask_pog'] = torch.LongTensor(pos_level_mask)
        data['level_mask_neg'] = torch.LongTensor(neg_level_mask)
        data['level_mask_gt'] = torch.LongTensor(gt_level_mask)
        data['pc'] = torch.tensor(pc_normal)
        data['name'] = mesh_name
        data['good_reward'] = torch.tensor([good_reward])
        data['bad_reward'] = torch.tensor([bad_reward])
        if len(pos_codes) >= self.max_seq_len:
            raise ValueError(
                f"Variable '{mesh_name}' has {len(pos_codes)} seqence, "
                f"exceeding maximum allowed {self.max_seq_len}"
            )
        if len(neg_codes) >= self.max_seq_len:
            raise ValueError(
                f"Variable '{mesh_name}' has {len(neg_codes)} seqence, "
                f"exceeding maximum allowed {self.max_seq_len}"
            )
        
        if pos_total_levels >= self.max_level_len:
            raise ValueError(
                f"Variable '{mesh_name}' has {pos_total_levels} levels, "
                f"exceeding maximum allowed {self.max_level_len}"
            )
        if neg_total_levels >= self.max_level_len:
            raise ValueError(
                f"Variable '{mesh_name}' has {neg_total_levels} levels, "
                f"exceeding maximum allowed {self.max_level_len}"
            )

        return data
    

    def _get_mesh_path(self, name):
        return os.path.join(self.mesh_dir, name)

    def _get_rig_path(self, name):
        return os.path.join(self.rig_info_dir, name)

    def __len__(self):
        return len(self.dataset)
    

    def __getitem__(self, index):
        max_attempts = 100
        for _ in range(max_attempts):
            try:
                return self.get_sample(index)
            except (ValueError, AssertionError) as e:
                print(f"跳过错误索引 {index}: {str(e)}")
                index = np.random.randint(0, len(self))
        raise RuntimeError(f"连续 {max_attempts} 次加载失败")
    

if __name__ == '__main__':
    config_path = 'config/hashmesh_pc_h20_ft_encoder_skelton_magic_RL.yaml'
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    train_dataset = MagicDataset(config)
    data = train_dataset.get_sample(0)
    print(data)
    