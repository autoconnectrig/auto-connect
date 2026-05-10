from contextlib import contextmanager
from torch import is_tensor
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random
import torch
import os
from tqdm import tqdm
# import pytorch.io
from collections import deque
from collections import defaultdict
def first(it):
    return it[0]

@contextmanager
def trackers(
    trainer,
    project_name: str,
    run_name = None,
    hps = None
):
    assert trainer.use_wandb_tracking

    trainer.accelerator.init_trackers(project_name, config = hps)

    if run_name is not None and len(trainer.accelerator.trackers) > 0:
        trainer.accelerator.trackers[0].run.name = run_name

    yield
    trainer.accelerator.end_training()


def custom_collate(data, pad_id = -1):
    is_dict = isinstance(first(data), dict)

    if is_dict:
        keys = first(data).keys()
        data = [d.values() for d in data]

    output = []

    for datum in zip(*data):
        if is_tensor(first(datum)):
            datum = pad_sequence(datum, batch_first = True, padding_value = pad_id)
        else:
            datum = list(datum)

        output.append(datum)
    output = tuple(output)

    if is_dict:
        output = dict(zip(keys, output))

    return output


def opt_collate_fn(batch, config=None):
    # conds
    pc = [item['pc'] for item in batch]
    results = {}
    results['pc'] = torch.from_numpy(np.stack(pc, axis=0)).float()
    results['model_path'] = [item['model_path'] for item in batch]
    results['uid'] = [item['uid'] for item in batch]

    if 'codes' in batch[0]:
        num_faces = [item['num_faces'] for item in batch]

        # get max len of this batch
        max_len = max([len(item['codes']) for item in batch])
        max_len = min(max_len, config['truncated_len'])  # 这里的truncated_len是指不包含sos, eos的最大长度

        # num cond tokens (may add face conds)
        num_cond_tokens = 1024
        if config['length_cond']:
            num_cond_tokens += 1 if config['fix_cond_len'] else 2
        if config['quad_cond']:
            num_cond_tokens += 1

        # pad or truncate to max_len, and prepare masks
        tokens = []
        labels = []
        masks = []
        num_tokens = []
        for item in batch:
            seq_len = len(item['codes'])
            if max_len >= seq_len:
                pad_len = max_len - seq_len

                tokens.append(np.concatenate([
                    # COND tokens will be inserted here later
                    np.full((9,), config['bos_token_id']),  # BOS
                    item['codes'],  # mesh tokens
                    np.full((9,), config['eos_token_id']),  # EOS
                    np.full((pad_len,), config['pad_token_id']),  # padding
                ], axis=0))  # [9+M+9]

                labels.append(np.concatenate([
                    np.full((num_cond_tokens + 9), -100),  # condition & BOS don't need to be supervised
                    item['codes'],  # tokens to be supervised
                    np.full((9,), config['eos_token_id']),  # EOS to be supervised
                    np.full((pad_len,), -100),  # padding
                ], axis=0))  # [C+9+M+9]

                masks.append(np.concatenate([
                    np.ones(num_cond_tokens + 9 + seq_len + 9),
                    np.zeros(pad_len)
                ], axis=0))  # [C+9+M+9]

                num_tokens.append(num_cond_tokens + 9 + seq_len + 9)
            else:
                codes = np.concatenate([
                    # COND tokens will be inserted here later
                    np.full((9,), config['bos_token_id']),  # BOS
                    item['codes'],  # mesh tokens
                    np.full((9,), config['eos_token_id']),  # EOS
                ], axis=0)

                seq_len = len(codes)
                truncated_len = 9 + config['truncated_len'] + 9

                # new truncating method 2
                ignore_num = 128 * 9
                p = random.random()
                if p < truncated_len / (seq_len + truncated_len):
                    # start from sos
                    codes = codes[: truncated_len]
                    contain_sos = True
                elif p < 1 - truncated_len / (seq_len + truncated_len):
                    # cut middle
                    start_ind = random.randint(1, (seq_len - truncated_len) // 9)
                    codes = codes[start_ind * 9:start_ind * 9 + truncated_len]
                    contain_sos = False
                else:
                    # end with eos
                    codes = codes[-truncated_len:]
                    contain_sos = False

                tokens.append(codes)

                label = np.concatenate([
                    np.full((num_cond_tokens), -100),  # condition & BOS don't need to be supervised
                    codes,  # tokens to be supervised
                ], axis=0)
                if contain_sos:
                    label[num_cond_tokens: num_cond_tokens + 9] = -100
                else:
                    label[num_cond_tokens: num_cond_tokens + ignore_num] = -100

                labels.append(label)

                masks.append(np.ones(num_cond_tokens + len(codes)))
                num_tokens.append(num_cond_tokens + len(codes))

        results['num_faces'] = torch.from_numpy(np.stack(num_faces, axis=0)).long()
        results['num_tokens'] = torch.from_numpy(np.stack(num_tokens, axis=0)).long()
        results['codes'] = torch.from_numpy(np.stack(tokens, axis=0)).long()
        results['labels'] = torch.from_numpy(np.stack(labels, axis=0)).long()
        results['masks'] = torch.from_numpy(np.stack(masks, axis=0)).bool()


    return results


class Node(object):
    def __init__(self, name=None, pos=None, is_body=None):
        self.name = name
        self.pos = pos
        self.is_body = is_body

class TreeNode(Node):
    def __init__(self, name, pos, is_body=None):
        super(TreeNode, self).__init__(name, pos, is_body)
        self.children = []
        self.parent = None

class Info:
    """
    Wrap class for rig information
    """
    def __init__(self, filename=None):
        self.body_joint = []
        self.joint_pos = {}
        self.joint_skin = []
        self.root = None
        self.parent = []
        self.filename = filename
        if self.filename is not None:
            self.load()

    def load(self):
        with open(self.filename, 'r') as f_txt:
            lines = f_txt.readlines()
        for line in lines:
            word = line.split()
            if word[0] == 'joints':
                self.joint_pos[word[1]] = [float(word[2]), float(word[3]), float(word[4])]
            elif word[0] == 'root':
                root_pos = self.joint_pos[word[1]]
                self.root = TreeNode(word[1], (root_pos[0], root_pos[1], root_pos[2]))
            # elif word[0] == 'skin':
            #     skin_item = word[1:]
            #     self.joint_skin.append(skin_item)
        self.loadHierarchy_recur(self.root, lines, self.joint_pos)

    def loadHierarchy_recur(self, node, lines, joint_pos):
        for li in lines:
            if li.split()[0] == 'hier' and li.split()[1] == node.name:
                pos = joint_pos[li.split()[2]]
                ch_node = TreeNode(li.split()[2], tuple(pos))
                node.children.append(ch_node)
                ch_node.parent = node
                self.loadHierarchy_recur(ch_node, lines, joint_pos)

    def update_joint_positions(self, new_joint_pos):
        # 更新字典
        self.joint_pos = new_joint_pos
        
        # 广度优先遍历更新树节点
        queue = deque([self.root])
        
        while queue:
            node = queue.popleft()
            if node.name in self.joint_pos:
                node.pos = tuple(self.joint_pos[node.name])
            for child in node.children:
                queue.append(child)

    def save(self, filename):
        """将骨骼信息保存到文件"""
        with open(filename, 'w') as file_info:
            # 写入关节位置
            for key, val in self.joint_pos.items():
                file_info.write(
                    'joints {0} {1:.8f} {2:.8f} {3:.8f}\n'.format(key, val[0], val[1], val[2]))
            
            # 写入根节点
            if self.root is not None:
                file_info.write('root {}\n'.format(self.root.name))
                
                # 写入层次关系（广度优先遍历）
                this_level = self.root.children
                while this_level:
                    next_level = []
                    for p_node in this_level:
                        file_info.write('hier {0} {1}\n'.format(p_node.parent.name, p_node.name))
                        next_level += p_node.children
                    this_level = next_level


def pre_lbs(joint_pos, root):
    num_joints = len(joint_pos)
    joint_dict, parents = get_joint_dict(root)
    joint_names = list(joint_dict.keys())
    joint_pos_in = [joint_pos[jn] for jn in joint_names]
    joint_pos_in = np.array(joint_pos_in)
    parents = np.array(parents)
    return parents, joint_dict



def get_joint_dict(root):
    parents= []
    parents.append(-1)
    joint_dict = {}
    joint_id_dict = {}
    currend_id = 0
    joint_level = []
    this_level = [root]
    while this_level:
        next_level = []
        tmp_joint_level = []
        for node in this_level:
            joint_dict[node.name] = node.pos
            joint_id_dict[node.name] = currend_id
            currend_id += 1

            # 按z坐标排序子节点 (新增排序) # new
            sorted_children = sorted(node.children, key=lambda x: x.pos[2])
            next_level += sorted_children
            # next_level += node.children  # old
            parent_idx = joint_id_dict[node.name]
            for _ in node.children:
                parents.append(parent_idx)
            tmp_joint_level.append(joint_id_dict[node.name])
        joint_level.append(tmp_joint_level)
        this_level = next_level
    assert len(parents) == len(joint_dict) == len(joint_id_dict)
    return joint_dict, parents



# class Info:
#     """
#     Wrap class for rig information
#     """
#     def __init__(self, rig_lines=None):
#         self.body_joint = []
#         self.joint_pos = {}
#         self.joint_skin = []
#         self.root = None
#         if rig_lines is not None:
#             self.load_from_lines(rig_lines)

#     def load_from_lines(self, lines):
#         hierarchy_lines = []
#         for line in lines:
#             word = line.strip().split()
#             if word[0] == 'joints':
#                 # joint_name = word[1]
#                 # if not joint_name.isascii():
#                 #     raise ValueError(f"非英文字符在关节名称中: {joint_name}，行内容: {line.strip()}")
#                 self.joint_pos[word[1]] = [float(word[2]), float(word[3]), float(word[4])]
#             elif word[0] == 'root':
#                 root_pos = self.joint_pos[word[1]]
#                 self.root = TreeNode(word[1], (root_pos[0], root_pos[1], root_pos[2]))
#                 hierarchy_lines.append(line)
#             elif word[0] == 'skin':
#                 self.joint_skin.append(word[1:])
#             elif word[0] == 'hier':
#                 hierarchy_lines.append(line)

#         self.loadHierarchy_recur(self.root, lines, self.joint_pos)

#     def loadHierarchy_recur(self, node, lines, joint_pos):
#         for li in lines:
#             if li.split()[0] == 'hier' and li.split()[1] == node.name:
#                 pos = joint_pos[li.split()[2]]
#                 ch_node = TreeNode(li.split()[2], tuple(pos))
#                 node.children.append(ch_node)
#                 ch_node.parent = node
#                 self.loadHierarchy_recur(ch_node, lines, joint_pos)

#     #     # 构建骨骼层次结构
#     #     if self.root:
#     #         self._build_hierarchy(hierarchy_lines)
            
#     # def _build_hierarchy(self, lines):
#     #     queue = deque([self.root])
#     #     while queue:
#     #         node = queue.popleft()
#     #         for line in lines:
#     #             parts = line.strip().split()
#     #             if parts[0] == 'hier' and parts[1] == node.name:
#     #                 child_name = parts[2]
#     #                 if child_name in self.joint_pos:
#     #                     child_node = TreeNode(
#     #                         child_name, 
#     #                         tuple(self.joint_pos[child_name])
#     #                     )
#     #                     node.children.append(child_node)
#     #                     child_node.parent = node
#     #                     queue.append(child_node)

#     def update_joint_positions(self, new_joint_pos):
#         # 更新字典
#         self.joint_pos = new_joint_pos
        
#         # 广度优先遍历更新树节点
#         queue = deque([self.root])
        
#         while queue:
#             node = queue.popleft()
#             if node.name in self.joint_pos:
#                 node.pos = tuple(self.joint_pos[node.name])
#             for child in node.children:
#                 queue.append(child)

#     def save(self, filename):
#         """将骨骼信息保存到文件"""
#         with open(filename, 'w') as file_info:
#             # 写入关节位置
#             for key, val in self.joint_pos.items():
#                 file_info.write(
#                     'joints {0} {1:.8f} {2:.8f} {3:.8f}\n'.format(key, val[0], val[1], val[2]))
            
#             # 写入根节点
#             if self.root is not None:
#                 file_info.write('root {}\n'.format(self.root.name))
                
#                 # 写入层次关系（广度优先遍历）
#                 this_level = self.root.children
#                 while this_level:
#                     next_level = []
#                     for p_node in this_level:
#                         file_info.write('hier {0} {1}\n'.format(p_node.parent.name, p_node.name))
#                         next_level += p_node.children
#                     this_level = next_level



# def get_joint_dict(root):
#     parents= []
#     parents.append(-1)
#     joint_dict = {}
#     joint_id_dict = {}
#     currend_id = 0
#     joint_level = []
#     this_level = [root]
#     while this_level:
#         next_level = []
#         tmp_joint_level = []
#         for node in this_level:
#             joint_dict[node.name] = node.pos
#             joint_id_dict[node.name] = currend_id
#             currend_id += 1
#             next_level += node.children
#             parent_idx = joint_id_dict[node.name]
#             for _ in node.children:
#                 parents.append(parent_idx)
#             tmp_joint_level.append(joint_id_dict[node.name])
#         joint_level.append(tmp_joint_level)
#         this_level = next_level
#     assert len(parents) == len(joint_dict) == len(joint_id_dict)
#     return joint_dict, parents


def deform_pose(joint_skin, joint_pos, root):
    num_vertices = len(joint_skin)
    num_joints = len(joint_pos)
    skin_gt_full = np.zeros((num_vertices, num_joints), dtype=np.float32)
    joint_dict, parents = get_joint_dict(root)
    joint_names = list(joint_dict.keys())
    joint_pos_in = [joint_pos[jn] for jn in joint_names]
    joint_pos_in = np.array(joint_pos_in)
    parents = np.array(parents)
    for v in range(num_vertices):
        skin = joint_skin[v]
        for w in np.arange(1, len(skin), 2):
            col_id = joint_names.index(skin[w])
            skin_gt_full[v, col_id] = skin[w+1]

    return skin_gt_full, parents, joint_dict


def dequantize_verts(verts, n_bits=7, add_noise=False):
    """Convert quantized vertices to floats."""
    scale = 0.5 #1.0
    min_range = -scale
    max_range = scale
    range_quantize = 2** n_bits - 1
    verts = verts.astype("float32")
    verts = verts * (max_range - min_range) / range_quantize + min_range
    if add_noise:
        verts += np.random.uniform(size=verts.shape) * (1 / range_quantize)
    return verts


def quantize_verts(joint_pos, n_bits=7):
    """Convert joint_pos in [-0.5., 0.5.] to discrete values in [0, n_bits**2 - 1]."""
    scale = 0.5 #1.0
    min_range = -scale
    max_range = scale
    range_quantize = 2**n_bits - 1
    verts_quantize = (joint_pos - min_range) * range_quantize / (max_range - min_range)
    verts_quantize = np.round(verts_quantize)
    return verts_quantize


# def sequence_to_tree(sequence, filename=None, save_seq=False, pred_score=None):
#     """从序列重建树结构，要求输入的sequence是严格按原BFS遍历生成的,exp38~41"""
#     joint_pos = {}
#     # 将序列拆分为坐标块和END标记
#     chunks = []
#     temp = []

#     # END是[128]
#     END = [128]
#     END2 = [129]
#     for val in sequence:
#         temp.append(val)
#         if temp == END:
#             chunks.append('END')
#             temp = []
#         if temp == END2:
#             chunks.append('END2')
#             temp = []
#         if len(temp) == 3:
#             chunks.append(temp.copy())
#             temp = []


#     # 校验根节点
#     if not chunks or chunks[0] in ('END', 'END2'):
#         raise ValueError("根节点缺失")
    
#     # 创建根节点
#     root_pos = dequantize_verts(np.array(chunks[0]))
#     root = TreeNode(name="root", pos=root_pos, is_body=True)
#     joint_pos[root.name] = root.pos
#     chunks = chunks[3:]  # 消耗已处理的根节点坐标 和 根结点后的END 和END2
    
#     # 初始化数据结构
#     parent_queue = deque()       # 等待处理子节点的父节点队列
#     current_parent = root        # 当前正在处理子节点的父节点
#     expecting_children = True    # 当前父节点是否还需要处理子节点
    
#     # 遍历后续所有块
#     for i in range(len(chunks)):
#         chunk = chunks[i]
#         if chunk == 'END':
#             # 遇到END标记：当前父节点的子节点处理完毕
#             if parent_queue:
#                 # 取出下一个待处理的父节点
#                 current_parent = parent_queue.popleft()
#                 expecting_children = True
#             else:
#                 # 队列为空，后续不应该再有节点
#                 expecting_children = False
#             continue
#         elif chunk == 'END2':
#             # 层级结束标记（可选项：验证层级完整性）
#             continue  # BFS自动维护层级，无需特殊处理
            
#         if not expecting_children:
#             raise ValueError("Invalid sequence: unexpected node after END")
            
#         # 创建新节点并挂载到当前父节点
#         new_node = TreeNode(name=f"auto_{i}", 
#                         pos=dequantize_verts(np.array(chunk)))
#         joint_pos[new_node.name] = new_node.pos
#         current_parent.children.append(new_node)
#         new_node.parent = current_parent
        
#         # 新节点需要进入队列等待处理其子节点
#         parent_queue.append(new_node)
    
#     if filename:
#         save(filename=filename, joint_pos=joint_pos, root=root, save_seq=save_seq, sequence=sequence, pred_score=pred_score)


#     return joint_pos


def sequence_to_tree(sequence, n_bits, filename=None, save_seq=False, pred_score=None):
    """从序列重建树结构，要求输入的sequence是严格按原BFS遍历生成的,exp38~41"""
    joint_pos = {}
    # 将序列拆分为坐标块和END标记
    chunks = []
    temp = []

    # END是[128]
    END = [2 ** n_bits]
    END2 = [2 ** n_bits + 1]
    for val in sequence:
        temp.append(val)
        if temp == END:
            chunks.append('END')
            temp = []
        if temp == END2:
            chunks.append('END2')
            temp = []
        if len(temp) == 3:
            chunks.append(temp.copy())
            temp = []


    # 校验根节点
    if not chunks or chunks[0] in ('END', 'END2'):
        raise ValueError("根节点缺失")
    
    # 创建根节点
    root_pos = dequantize_verts(np.array(chunks[0]), n_bits=n_bits)
    root = TreeNode(name="root", pos=root_pos, is_body=True)
    joint_pos[root.name] = root.pos
    chunks = chunks[2:]  # 消耗已处理的根节点坐标 和 根结点后的END 和END2
    
    # 初始化数据结构
    parent_queue = deque()       # 等待处理子节点的父节点队列
    current_parent = root        # 当前正在处理子节点的父节点
    expecting_children = True    # 当前父节点是否还需要处理子节点
    
    # 遍历后续所有块
    for i in range(len(chunks)):
        chunk = chunks[i]
        if chunk == 'END':
            # 遇到END标记：当前父节点的子节点处理完毕
            if parent_queue:
                # 取出下一个待处理的父节点
                current_parent = parent_queue.popleft()
                expecting_children = True
            else:
                # 队列为空，后续不应该再有节点
                expecting_children = False
            continue
        elif chunk == 'END2':
            # 层级结束标记（可选项：验证层级完整性）
            continue  # BFS自动维护层级，无需特殊处理
            
        if not expecting_children:
            raise ValueError("Invalid sequence: unexpected node after END")
            
        # 创建新节点并挂载到当前父节点
        new_node = TreeNode(name=f"auto_{i}", 
                        pos=dequantize_verts(np.array(chunk), n_bits=n_bits))
        joint_pos[new_node.name] = new_node.pos
        current_parent.children.append(new_node)
        new_node.parent = current_parent
        
        # 新节点需要进入队列等待处理其子节点
        parent_queue.append(new_node)
    
    if filename:
        save(filename=filename, joint_pos=joint_pos, root=root, save_seq=save_seq, sequence=sequence, pred_score=pred_score)


    return joint_pos


# def flatten_to_sequence_bfs_ori(root):
#     """BFS遍历树, 父节点的最后一个子节点后要跟一个END，每一层要跟一个END2，每个父节点的子节点按照高度排序，exp38~41"""
#     # END = [128, 128, 128]
#     # END2 = [129, 129, 129]

#     END = [128]
#     END2 = [129]
#     sequence = []
    
#     if root is None:
#         return sequence

#     # 队列元素: (当前节点, 父节点, 是否是父节点的最后一个子节点, 当前层级)
#     queue = deque([(root, None, False, 0)])
#     current_level = 0

#     while queue:
#         node, parent, is_last_child, level = queue.popleft()

#         # 检测是否进入新层级
#         if level > current_level:
#             sequence.extend(END2)  # 当前层级结束添加END2
#             current_level = level

#         # 处理当前节点
#         if node is not None:
#             # 添加节点坐标
#             quantized_pos = quantize_verts(np.array(node.pos)).tolist()
#             sequence.extend(quantized_pos)

#             # 按z坐标排序子节点（升序）
#             sorted_children = sorted(node.children, key=lambda x: x.pos[2])  # 根据z坐标排序
#             num_children = len(sorted_children)

#             # 将排序后的子节点加入队列
#             for idx, child in enumerate(sorted_children):
#                 is_child_last = (idx == num_children - 1)
#                 queue.append((child, node, is_child_last, level + 1))

#             # 如果没有子节点，插入None标记
#             if num_children == 0:
#                 queue.append((None, node, True, level + 1))

#         # 处理END标记逻辑
#         if parent is None:
#             sequence.extend(END)
#         elif is_last_child:
#             sequence.extend(END)

#     # 最后一层结束添加END2
#     sequence.extend(END2)
#     return sequence

def flatten_to_sequence_bfs(root, n_bits):
    """BFS遍历树，生成带层级和父子关系的序列，最后一层无END/END2"""
    END = [2 ** n_bits]
    END2 = [2 ** n_bits + 1]
    sequence = []
    
    if root is None:
        return sequence

    # 计算树的最大深度
    def get_max_depth(node):
        if not node.children:
            return 0
        return 1 + max(get_max_depth(child) for child in node.children)
    max_level = get_max_depth(root)  # 根节点为level 0时的最大层级
    queue = deque([(root, None, False, 0)])
    current_level = 0

    while queue:
        node, parent, is_last_child, level = queue.popleft()

        # 层级切换时添加END2（最后一层除外）
        if level > current_level:
            if current_level < max_level + 1:  # 非最后一层才加END2
                sequence.extend(END2)
            current_level = level

        # 处理当前节点
        if node is not None:
            # 添加节点坐标
            quantized_pos = quantize_verts(np.array(node.pos), n_bits=n_bits).tolist()
            sequence.extend(quantized_pos)

            # 按z坐标排序子节点
            sorted_children = sorted(node.children, key=lambda x: x.pos[2])
            num_children = len(sorted_children)

            # 将子节点加入队列（不再添加None节点）
            for idx, child in enumerate(sorted_children):
                is_child_last = (idx == num_children - 1)
                queue.append((child, node, is_child_last, level + 1))

            if num_children == 0:
                queue.append((None, node, True, level + 1))

        # 添加END标记（非最后一层才添加）
        if current_level < max_level + 1:
            # if parent is None:  # 根节点特殊处理
            #     sequence.extend(END)
            if is_last_child:  # 普通节点的最后一个子节点
                sequence.extend(END)

    return sequence

def flatten_to_bfs_and_index(root, joint_pos_dict):
    """
    BFS遍历树结构，返回：
    1. 关节位置数组（Nx3）
    2. BFS顺序的父子关系列表（根节点的父节点为自身，索引0）
    """
    # 确保根节点是字典的第一个键（索引0）
    joint_names = list(joint_pos_dict.keys())
    if root.name not in joint_names:
        raise ValueError("Root node not in joint_pos_dict")
    if joint_names[0] != root.name:
        # 将根节点移动到字典首位
        joint_names = [root.name] + [name for name in joint_names if name != root.name]
    
    # 生成名称到索引的映射
    name_to_index = {name: i for i, name in enumerate(joint_names)}
    
    # 生成关节位置数组
    joint_pos_array = np.array([joint_pos_dict[name] for name in joint_names], dtype=np.float16)
    
    # 生成BFS顺序列表
    bfs_order_list = []
    queue = deque([root] if root else [])
    
    while queue:
        node = queue.popleft()
        current_index = name_to_index[node.name]
        
        # 关键修改：根节点的父节点设为自身（索引0）
        if node == root:
            parent_index = 0  # 根节点的父节点是自身
        else:
            parent_index = name_to_index[node.parent.name] if node.parent else -1
        
        bfs_order_list.append([current_index, parent_index])
        
        # 按z坐标排序子节点
        sorted_children = sorted(node.children, key=lambda x: x.pos[2])
        for child in sorted_children:
            queue.append(child)
    
    return joint_pos_array, bfs_order_list


def save(filename, joint_pos, root, save_seq=False, sequence=None, pred_score=None):
    with open(filename, 'w') as file_info:
        for key, val in joint_pos.items():
            file_info.write(
                'joints {0} {1:.8f} {2:.8f} {3:.8f}\n'.format(key, val[0], val[1], val[2]))
        file_info.write('root {}\n'.format(root.name))

        this_level = root.children
        while this_level:
            next_level = []
            for p_node in this_level:
                file_info.write('hier {0} {1}\n'.format(p_node.parent.name, p_node.name))
                next_level += p_node.children
            this_level = next_level
            
        if save_seq:
            if isinstance(sequence, np.ndarray):
                sequence = sequence.astype(int).tolist()  # 确保整数类型
            seq_str = ' '.join(map(str, sequence))
            file_info.write('sequence {}\n'.format(seq_str))
            if pred_score is not None:
                for key, value in pred_score.items():
                    file_info.write('{} {}\n'.format(key, value))

def get_level_info_from_sequence(sequence, n_bits):
    """
    根据序列推断层级信息
    :param sequence: 输入的序列，包含坐标、END(128)、END2(129)
    :return: (level_mask, total_levels)
    """
    current_level = 0
    max_level = 0
    level_mask = []
    
    for elem in sequence:
        # 所有元素默认继承当前层级
        level_mask.append(current_level)
        
        # 更新最大层级（坐标和END会影响当前层级最大值）
        if elem != 2 ** n_bits + 1:  # 非END2元素
            max_level = max(max_level, current_level)
        
        # 处理END2标记（层级递增）
        if elem == 2 ** n_bits + 1:
            # END2标记后进入下一层级
            current_level += 1
    
    # 计算总层数（最大层级+1）
    total_levels = max_level + 1
    
    return level_mask, total_levels




if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Test skeleton sequence utilities')
    parser.add_argument('--rig_info', type=str, required=True, help='Path to rig info file')
    args = parser.parse_args()

    rig_info = Info(filename=args.rig_info)
    sequence = flatten_to_sequence_bfs(rig_info.root, n_bits=8)
    skel = sequence_to_tree(sequence, n_bits=8)
    print(f"Sequence length: {len(sequence)}")
    print(f"Skeleton joints: {len(skel)}")
