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
from lbs import lbs
from utils import *

class RigNetDataset(Dataset):
    def __init__(self, config, split='train'):
        self.config = config
        self.split = split
        # normalized rig_info_path
        self.rig_info_dir = config['rig_info_dir']
        # normalized obj_path
        self.mesh_dir = config['obj_dir']

        self.max_seq_len = config['max_seq_len']
        self.max_level_len = config['max_level_len']
        self.pc_num = config['pc_num']
        self.need_aug = split == 'train'
        self.shift_scale = config['shift_scale']

        self.dataset = self.load_dataset(split)

        print("dataset size %d" % len(self))


    def load_dataset(self, split):
        dataset = {}
        model_list = []
        if split == 'train':
            train_set_txt = os.path.join(os.path.dirname(self.mesh_dir), 'train_final.txt')
            with open(train_set_txt, 'r') as file:
                for line in file:
                    name = line.strip()
                    mesh_path = self._get_mesh_path(name)   
                    rig_info_path = self._get_rig_path(name)
                    if not os.path.exists(rig_info_path):
                        continue
                    if not os.path.exists(mesh_path):
                        continue
                    model_list.append(name)
        elif split == 'test':
            test_set_txt = os.path.join(os.path.dirname(self.mesh_dir), 'test_final.txt')
            with open(test_set_txt, 'r') as file:
                for line in file:
                    name = line.strip()
                    mesh_path = self._get_mesh_path(name)   
                    rig_info_path = self._get_rig_path(name)
                    if not os.path.exists(rig_info_path):
                        continue
                    if not os.path.exists(mesh_path):
                        continue
                    model_list.append(name)

        dataset['name'] = model_list

        return dataset

    def rotate_mesh_with_normal(self, vertices, pc_coor, normal, joint_pos):
        angle_y = np.random.uniform(0, 2 * np.pi)

        R_y = np.array([[np.cos(angle_y), 0, np.sin(angle_y)],
                        [0, 1, 0],
                        [-np.sin(angle_y), 0, np.cos(angle_y)]])

        rotated_vertices = np.dot(vertices, R_y.T)
        rotated_pc = np.dot(pc_coor, R_y.T)
        rotated_normal = np.dot(normal, R_y.T)

        # 旋转关节
        for j_name in joint_pos:
            pos = np.array(joint_pos[j_name]).flatten() 
            rotated_pos = np.dot(pos, R_y.T)
            joint_pos[j_name] = [
                float(rotated_pos[0]),
                float(rotated_pos[1]),
                float(rotated_pos[2])
            ]

        return rotated_vertices, rotated_pc, rotated_normal, joint_pos

    # def rotate_mesh_with_normal(self, vertices, pc_coor, normal, joint_pos):
    #     # 生成三个随机旋转角度（弧度制）
    #     angle_x = np.random.uniform(0, 2 * np.pi)
    #     angle_y = np.random.uniform(0, 2 * np.pi)
    #     angle_z = np.random.uniform(0, 2 * np.pi)
        
    #     # 构建三个轴的旋转矩阵
    #     # X轴旋转矩阵
    #     R_x = np.array([[1, 0, 0],
    #                     [0, np.cos(angle_x), -np.sin(angle_x)],
    #                     [0, np.sin(angle_x), np.cos(angle_x)]])
        
    #     # Y轴旋转矩阵（保持原逻辑）
    #     R_y = np.array([[np.cos(angle_y), 0, np.sin(angle_y)],
    #                     [0, 1, 0],
    #                     [-np.sin(angle_y), 0, np.cos(angle_y)]])
        
    #     # Z轴旋转矩阵
    #     R_z = np.array([[np.cos(angle_z), -np.sin(angle_z), 0],
    #                     [np.sin(angle_z), np.cos(angle_z), 0],
    #                     [0, 0, 1]])
        
    #     # 组合旋转顺序：Z -> Y -> X（可根据需求调整顺序）
    #     R_total = np.dot(R_z, np.dot(R_y, R_x))
        
    #     # 应用组合旋转
    #     rotated_vertices = np.dot(vertices, R_total.T)
    #     rotated_pc = np.dot(pc_coor, R_total.T)
    #     rotated_normal = np.dot(normal, R_total.T)
        
    #     # 旋转关节
    #     for j_name in joint_pos:
    #         pos = np.array(joint_pos[j_name]).flatten() 
    #         rotated_pos = np.dot(pos, R_total.T)
    #         joint_pos[j_name] = [
    #             float(rotated_pos[0]),
    #             float(rotated_pos[1]),
    #             float(rotated_pos[2])
    #         ]
        
    #     return rotated_vertices, rotated_pc, rotated_normal, joint_pos
    
    def deformation(self, gt, v0, parents, joint_pos):
        joint_names = list(joint_pos.keys())
        joint_pos = [joint_pos[jn] for jn in joint_names]
        joint_pos = np.array(joint_pos)


        theta = np.random.normal(scale=25, size=joint_pos.shape)
        num_samples = 1
        random_indices = np.random.choice(len(joint_pos), size=num_samples, replace=False)
        mask = np.zeros(theta.shape)
        mask[random_indices] = 1.0
        theta *= mask

        v_trans, j_trans, T_gt = lbs(v0, theta, joint_pos, parents, gt, verbose=True)


        trans_joint_pos = {}
        for i in range(len(joint_names)):
            trans_joint_pos[joint_names[i]] = j_trans[i]

        return v_trans, trans_joint_pos

    def aug(self, vertices, pc_coor, normal, joint_pos):

        # 生成缩放因子
        x_lims = (0.5, 1.5)
        y_lims = (0.5, 1.5)
        z_lims = (0.5, 1.5)

        x = np.random.uniform(low=x_lims[0], high=x_lims[1], size=(1,))
        y = np.random.uniform(low=y_lims[0], high=y_lims[1], size=(1,))
        z = np.random.uniform(low=z_lims[0], high=z_lims[1], size=(1,))

        # === 1. 缩放 ===
        # 缩放顶点、点云、法线
        vertices = np.stack([vertices[:, 0] * x, vertices[:, 1] * y, vertices[:, 2] * z], axis=-1)
        pc_coor = np.stack([pc_coor[:, 0] * x, pc_coor[:, 1] * y, pc_coor[:, 2] * z], axis=-1)
        normal = np.stack([normal[:, 0] * (1/x), normal[:, 1] * (1/y), normal[:, 2] * (1/z)], axis=-1)
        # 缩放关节位置
        for j_name in joint_pos:
            joint_pos[j_name] = [joint_pos[j_name][0] * float(x),
                                joint_pos[j_name][1] * float(y),
                                joint_pos[j_name][2] * float(z)]
            

        # === 2. 绕Y轴旋转 ===
        # 归一化法线
        normal = normal / np.linalg.norm(normal, axis=1, keepdims=True)
        vertices, pc_coor, normal, joint_pos = self.rotate_mesh_with_normal(vertices, pc_coor, normal, joint_pos)

        # === 3. 中心化 ===
        joints_array = np.array([list(pos) for pos in joint_pos.values()], dtype=np.float32)
        all_points = np.vstack([vertices, joints_array])  # 合并顶点和关节
        bounds = np.array([all_points.min(axis=0), all_points.max(axis=0)])
        center = (bounds[0] + bounds[1]) / 2
        vertices = vertices - center
        pc_coor = pc_coor - center
        # 关节中心化
        for j_name in joint_pos:
            joint_pos[j_name] = [joint_pos[j_name][0] - float(center[0]),
                                joint_pos[j_name][1] - float(center[1]),
                                joint_pos[j_name][2] - float(center[2])]


        # === 5. 归一化到[-0.5, 0.5] ===
        joints_array = np.array([list(pos) for pos in joint_pos.values()], dtype=np.float32)
        all_points = np.vstack([vertices, joints_array])  # 合并顶点和关节
        bounds = np.array([all_points.min(axis=0), all_points.max(axis=0)])
        max_span = (bounds[1] - bounds[0]).max()
        scale_factor = 1.0 / max_span
        vertices = vertices * scale_factor
        pc_coor = pc_coor * scale_factor
        # 关节归一化
        for j_name in joint_pos:
            joint_pos[j_name] = [joint_pos[j_name][0] * float(scale_factor),
                                joint_pos[j_name][1] * float(scale_factor),
                                joint_pos[j_name][2] * float(scale_factor)]
            
        # # === 5. 随机平移 ===
        x_lims=(-self.shift_scale, self.shift_scale)
        y_lims=(-self.shift_scale, self.shift_scale)
        z_lims=(-self.shift_scale, self.shift_scale)
        x = np.random.uniform(low=x_lims[0], high=x_lims[1], size=(1,))
        y = np.random.uniform(low=y_lims[0], high=y_lims[1], size=(1,))
        z = np.random.uniform(low=z_lims[0], high=z_lims[1], size=(1,))
        x = max(min(x, 0.5 - vertices[:, 0].max()) , -0.5 - vertices[:, 0].min())
        y = max(min(y, 0.5 - vertices[:, 1].max()) , -0.5 - vertices[:, 1].min())
        z = max(min(z, 0.5 - vertices[:, 2].max()) , -0.5 - vertices[:, 2].min())
        vertices = np.stack([vertices[:, 0] + x, vertices[:, 1] + y, vertices[:, 2] + z], axis=-1)
        pc_coor = np.stack([pc_coor[:, 0] + x, pc_coor[:, 1] + y, pc_coor[:, 2] + z], axis=-1)
        # 平移关节
        for j_name in joint_pos:
            joint_pos[j_name] = [joint_pos[j_name][0] + float(x),
                                joint_pos[j_name][1] + float(y),
                                joint_pos[j_name][2] + float(z)]
            


        # === 在平移关节后添加裁剪 ===
        for j_name in joint_pos:
            # 对每个坐标分量裁剪到 [-0.5, 0.5]
            joint_pos[j_name] = [
                np.clip(joint_pos[j_name][0], -0.5, 0.5).item(),  # 转为标量
                np.clip(joint_pos[j_name][1], -0.5, 0.5).item(),
                np.clip(joint_pos[j_name][2], -0.5, 0.5).item()
            ]
        vertices = vertices.clip(-0.5, 0.5)



        assert vertices.min() >= -0.50 and vertices.max() <= 0.50, f"vertices positions out of range: min={vertices.min():.5f}, max={vertices.max():.5f}"
        all_coords = [coord for pos in joint_pos.values() for coord in pos]
        min_val = min(all_coords)
        max_val = max(all_coords)
        assert min_val >= -0.50 and max_val <= 0.50, f"Joint positions out of range: min={min_val:.5f}, max={max_val:.5f}"
        

        return vertices, pc_coor, normal, joint_pos


    def sample_pc(self, mesh_path, pc_num, joint_pos, skin_gt_full=None, parents=None, with_normal=True):

        mesh = trimesh.load(mesh_path, force='mesh', process=False)

        vertices = mesh.vertices
        faces = mesh.faces
        # mesh.export('./ori.obj')

        # 随机选择一个joint进行旋转
        if skin_gt_full is not None and self.need_aug:
            if len(vertices) != len(skin_gt_full):
                raise ValueError(
                    f"Variable '{mesh_path}' has {len(vertices)} vertices, "
                    f"but {len(skin_gt_full)} skin"
                )
            vertices, joint_pos = self.deformation(skin_gt_full, v0=vertices, parents=parents, 
                                        joint_pos=joint_pos)
            # # 创建形变后的mesh对象
            # mesh = trimesh.Trimesh(
            #     vertices=vertices,
            #     faces=mesh.faces,
            #     process=False
            # )

            # deformed_mesh = trimesh.Trimesh(
            #     vertices=vertices,  # 使用增强后的顶点
            #     faces=faces,        # 保持原始面连接
            #     process=False       # 禁用自动修复
            # )
            # deformed_mesh.export('./deformed.obj')



        if not with_normal:
            points, _ = mesh.sample(pc_num, return_index=True)
            return points

        points, face_idx = mesh.sample(100000, return_index=True)
        normals = mesh.face_normals[face_idx]


        # 整体缩放/平移/旋转
        if self.need_aug:
            vertices, points, normals, joint_pos = self.aug(vertices, points, normals, joint_pos)

            # auged_mesh = trimesh.Trimesh(
            #     vertices=vertices,  # 使用增强后的顶点
            #     faces=faces,        # 保持原始面连接
            #     process=False       # 禁用自动修复
            # )
            # auged_mesh.export('./aug.obj')


        pc_normal = np.concatenate([points, normals], axis=-1, dtype=np.float16)

        # random sample point cloud
        ind = np.random.choice(pc_normal.shape[0], pc_num, replace=False)
        pc_normal = pc_normal[ind]
        
        return pc_normal, joint_pos


    def get_sample(self, index):
        name = self.dataset['name'][index]
        mesh_path = self._get_mesh_path(name)   
        rig_info_path = self._get_rig_path(name)
        if not os.path.exists(rig_info_path):
            raise ValueError(
                f"{rig_info_path} not exists"
            )
        if not os.path.exists(mesh_path):
            raise ValueError(
                f"{mesh_path} not exists"
            )



        rig_info = Info(filename=rig_info_path)

        # 不使用joint的aug
        joint_pos = rig_info.joint_pos.copy()  
        pc_normal, joint_pos = self.sample_pc(mesh_path, self.pc_num, joint_pos)

        # 使用joint的aug
        # skin_gt_full, parents, joint_pos = deform_pose(rig_info.joint_skin, rig_info.joint_pos, rig_info.root)
        # joint_pos = joint_pos.copy()
        # pc_normal, joint_pos = self.sample_pc(mesh_path, self.pc_num, joint_pos, skin_gt_full, parents)


        if self.need_aug:
            # 把旋转平移后的joint重新写到rig的node中
            rig_info.update_joint_positions(joint_pos)

        # rig_info.save('./aug_rig.txt')

        codes = flatten_to_sequence_bfs(rig_info.root)  
        level_mask, total_levels = get_level_info_from_sequence(codes)  
        data = {}
        data['codes'] = torch.LongTensor(codes)
        data['level_mask'] = torch.LongTensor(level_mask)
        data['pc'] = torch.tensor(pc_normal)
        data['name'] = name
        data['rig_info_path'] = rig_info_path
        if len(codes) >= self.max_seq_len:
            raise ValueError(
                f"Variable '{name}' has {len(codes)} seqence, "
                f"exceeding maximum allowed {self.max_seq_len}"
            )
        if total_levels >= self.max_level_len:
            raise ValueError(
                f"Variable '{name}' has {total_levels} levels, "
                f"exceeding maximum allowed {self.max_level_len}"
            )
        return data


    def _get_mesh_path(self, name):
        return os.path.join(self.mesh_dir, name + '.obj')

    def _get_rig_path(self, name):
        return os.path.join(self.rig_info_dir, name + '.txt')

    def __len__(self):
        return len(self.dataset['name'])
    

    def __getitem__(self, index):
            try:
                return self.get_sample(index)
            except (ValueError, AssertionError) as e:
                print(f"跳过错误索引 {index}: {str(e)}")
                index = np.random.randint(0, len(self))
                return self.get_sample(index)
    

if __name__ == '__main__':
    config_path = 'config/hashmesh_pc_h20_ft_encoder_skelton_magic.yaml'
    with open(config_path, "r") as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
    