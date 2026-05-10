# Modified from https://github.com/zhan-xu/RigNet

import numpy as np
from collections import deque
##### for quantitative calculation

# from utils import *



def parse_joints_and_bones(file_path):
    joints = []
    name_to_index = {}
    bones = []
    
    with open(file_path, 'r') as f:
        lines = [line.strip() for line in f if line.strip()]
    
    # 解析关节位置到NumPy数组
    for line in lines:
        if line.startswith('joints'):
            _, name, x, y, z = line.split(maxsplit=4)
            joints.append([float(x), float(y), float(z)])
            name_to_index[name] = len(joints) - 1
    
    # 转换为3D坐标矩阵 [N, 3]
    joint_matrix = np.array(joints, dtype=np.float32)
    
    # 解析骨骼连接关系
    for line in lines:
        if line.startswith('hier'):
            _, parent, child = line.split()
            bones.append((name_to_index[parent], name_to_index[child]))
    
    return joint_matrix, np.array(bones, dtype=np.int32)

class Node(object):
    def __init__(self, name, pos):
        self.name = name
        self.pos = pos


class TreeNode(Node):
    def __init__(self, name, pos):
        super(TreeNode, self).__init__(name, pos)
        self.children = []
        self.parent = None



class Info:
    def __init__(self, filename=None):
        self.joint_pos = {}
        self.parent_map = {}  # 记录每个节点的父节点
        self.child_map = {}   # 记录每个节点的子节点
        self.root = None
        self.filename = filename
        if filename:
            self.load()

    def load(self):
        # 第一阶段：加载所有关节
        with open(self.filename, 'r') as f:
            for line in f:
                if line.startswith('joints'):
                    parts = line.strip().split()
                    self.joint_pos[parts[1]] = tuple(map(float, parts[2:5]))

        # 第二阶段：建立层级关系
        with open(self.filename, 'r') as f:
            for line in f:
                if line.startswith('hier'):
                    _, parent, child = line.strip().split()
                    # 初始化节点关系
                    if parent not in self.child_map:
                        self.child_map[parent] = []
                    self.child_map[parent].append(child)
                    self.parent_map[child] = parent

        # 自动寻找根节点（没有父节点的节点）
        roots = [name for name in self.joint_pos if name not in self.parent_map]
        if len(roots) == 1:
            self.root = roots[0]
        else:
            self.root = None

    def is_tree(self):
        """验证是否为有效树结构的完整方法"""
        # 条件1：必须有且只有一个根节点
        roots = [name for name in self.joint_pos if name not in self.parent_map]
        if len(roots) != 1:
            return False
        
        root = roots[0]
        
        # 条件2：所有非根节点必须有且只有一个父节点
        for name in self.joint_pos:
            if name != root and name not in self.parent_map:
                return False
        
        # 条件3：BFS遍历验证连通性和无环性
        visited = set()
        queue = [root]
        visited.add(root)
        
        while queue:
            current = queue.pop(0)
            for child in self.child_map.get(current, []):
                # 验证父节点一致性
                if self.parent_map[child] != current:
                    return False
                
                # 检测循环
                if child in visited:
                    return False
                
                visited.add(child)
                queue.append(child)
        
        # 条件4：所有节点必须可达
        if len(visited) != len(self.joint_pos):
            missing = set(self.joint_pos.keys()) - visited
            return False
        
        return True

def chamfer_dist(pt1, pt2):
    pt1 = pt1[np.newaxis, :, :]
    pt2 = pt2[:, np.newaxis, :]
    dist = np.sqrt(np.sum((pt1 - pt2) ** 2, axis=2))
    min_left = np.mean(np.min(dist, axis=0))
    min_right = np.mean(np.min(dist, axis=1))
    return (min_left + min_right) / 2

def oneway_chamfer(pt_src, pt_dst):
    pt1 = pt_src[np.newaxis, :, :]
    pt2 = pt_dst[:, np.newaxis, :]
    dist = np.sqrt(np.sum((pt1 - pt2) ** 2, axis=2))
    avg_dist = np.mean(np.min(dist, axis=0))
    return avg_dist

def joint2bone_chamfer_dist(joints1, bones1, joints2, bones2):
    bone_sample_1 = sample_skel(joints1, bones1)
    bone_sample_2 = sample_skel(joints2, bones2)
    dist1 = oneway_chamfer(joints1, bone_sample_2)
    dist2 = oneway_chamfer(joints2, bone_sample_1)
    return (dist1 + dist2) / 2

def bone2bone_chamfer_dist(joints1, bones1, joints2, bones2):
    bone_sample_1 = sample_skel(joints1, bones1)
    bone_sample_2 = sample_skel(joints2, bones2)
    return chamfer_dist(bone_sample_1, bone_sample_2)

def sample_bone(p_pos, ch_pos):
    ray = ch_pos - p_pos

    bone_length = np.linalg.norm(p_pos - ch_pos)
    num_step = np.round(bone_length / 0.005).astype(int)
    i_step = np.arange(0, num_step + 1)
    unit_step = ray / (num_step + 1e-30)
    unit_step = np.repeat(unit_step[np.newaxis, :], num_step + 1, axis=0)
    res = p_pos + unit_step * i_step[:, np.newaxis]
    return res

def sample_skel(joints, bones):
    bone_sample = []
    for parent_idx, child_idx in bones:
        p_pos = joints[parent_idx]
        ch_pos = joints[child_idx]
        res = sample_bone(p_pos, ch_pos)
        bone_sample.append(res)
    
    if bone_sample:
        bone_sample = np.concatenate(bone_sample, axis=0)
    else:
        bone_sample = np.empty((0, 3))
    
    return bone_sample



if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate rigging results')
    parser.add_argument('--pred', type=str, required=True, help='Path to predicted rig info file')
    parser.add_argument('--gt', type=str, required=True, help='Path to ground truth rig info file')
    args = parser.parse_args()

    pred_joints, pred_bones = parse_joints_and_bones(args.pred)
    gt_joints, gt_bones = parse_joints_and_bones(args.gt)

    j2j_cd = chamfer_dist(pred_joints, gt_joints)
    j2b_cd = joint2bone_chamfer_dist(pred_joints, pred_bones, gt_joints, gt_bones)
    b2b_cd = bone2bone_chamfer_dist(pred_joints, pred_bones, gt_joints, gt_bones)

    print(f"J2J Chamfer Distance: {j2j_cd:.6f}")
    print(f"J2B Chamfer Distance: {j2b_cd:.6f}")
    print(f"B2B Chamfer Distance: {b2b_cd:.6f}")
