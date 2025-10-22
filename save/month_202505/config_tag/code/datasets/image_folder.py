"""
datasets/image_folder.py - 光场显微镜图像数据集实现

这个文件实现了光场显微镜数据的基础加载功能：
1. 扫描和加载TIFF格式的光场数据
2. 支持多种缓存策略优化I/O性能
3. 灵活的文件过滤和排序机制
4. 配对数据集支持（光场+体积数据）

设计考虑：
- 光场数据通常很大，需要高效的缓存策略
- 支持不同的文件命名约定
- 内存和磁盘空间的平衡
- 训练时的数据重复策略
"""

import os
import json
from PIL import Image
import pickle
import imageio
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision import transforms
import tifffile
import re

from datasets import register
from utils import *


@register('image-folder')
class ImageFolder(Dataset):
    """
    单一文件夹的光场图像数据集
    
    这是SeReNet项目的基础数据集类，专门用于加载光场显微镜的TIFF图像数据。
    支持多种缓存策略和数据管理方式，适应不同的内存和存储条件。
    
    典型的光场数据格式：
    - 文件格式：TIFF（.tif）
    - 数据结构：4D张量 (Views, Height, Width) 或 (Views, Depth, Height, Width)
    - 数据类型：float32
    - 文件大小：通常几MB到几GB
    
    使用场景：
    1. 训练数据加载：配合wrapper进行预处理
    2. 验证数据管理：确保一致的数据访问
    3. 大规模数据集的高效管理
    """
    
    def __init__(self, root_path_1, tag=None, split_file=None, split_key=None, 
                 first_k=None, last_k=None, repeat=1, cache='none'):
        """
        初始化图像文件夹数据集
        
        Args:
            root_path_1 (str): 数据文件夹路径
                例如: "../../../../trainingset/bubtub_Nnum13/x3_synthetic/"
                
            tag (str, optional): 数据标签，影响文件排序方式
                - 'beads': 微球数据，使用特殊的编号排序
                - 'test_No': 测试数据，提取数字进行排序
                - None: 默认按文件名排序
                
            split_file (str, optional): 数据分割文件路径（JSON格式）
                用于预定义的训练/验证/测试分割
                
            split_key (str, optional): 分割文件中的键名
                例如: 'train', 'val', 'test'
                
            first_k (int, optional): 只使用前k个文件
                用于快速调试或小规模实验
                
            last_k (int, optional): 只使用后k个文件
                用于数据集的特定子集
                
            repeat (int): 数据重复次数
                每个epoch中每个样本使用的次数
                用于数据增强和平衡小数据集
                
            cache (str): 缓存策略
                - 'none': 每次从原始文件读取（节省内存）
                - 'bin': 预处理为pickle文件（平衡性能和存储）
                - 'in_memory': 完全加载到内存（最快访问）
        """
        self.repeat = repeat
        self.cache = cache

        # ===========================
        # 文件发现和过滤
        # ===========================
        # 扫描目录，只保留TIFF文件
        filenames = os.listdir(root_path_1)
        filenames = [filename for filename in filenames if ('.tif') in filename]
        
        # 根据数据类型进行文件排序
        if split_file is None:
            if tag == 'beads':
                # 微球数据的特殊排序：提取第5位到倒数第8位的数字
                # 文件名格式可能类似：beads_001_data.tif
                filenames = sorted(filenames, key=lambda x: int(x[5:-8]))
                
            elif tag == 'test_No':
                # 测试数据排序：提取文件名中的第一个数字
                # 文件名格式可能类似：test123.tif, sample456.tif
                filenames = sorted(filenames, 
                                 key=lambda x: int(re.search(r'\d+', x).group()))
            else:
                # 默认排序：按文件名（去除扩展名）字典序排序
                filenames = sorted(filenames, key=lambda x: (x[:-4]))
        else:
            # 使用预定义的数据分割文件
            with open(split_file, 'r') as f:
                split_data = json.load(f)
                filenames = split_data[split_key]
        
        # ===========================
        # 文件子集选择
        # ===========================
        # 选择前k个文件（用于快速实验）
        if first_k is not None:
            filenames = filenames[:first_k]
            
        # 选择后k个文件（用于特定测试）
        if last_k is not None:
            filenames = filenames[-last_k:]

        # ===========================
        # 缓存策略实现
        # ===========================
        self.files = []
        
        for filename in filenames:
            file_path = os.path.join(root_path_1, filename)

            if cache == 'none':
                # 策略1: 无缓存 - 存储文件路径，每次读取时加载
                # 优点：内存占用最小
                # 缺点：I/O开销大，训练速度慢
                self.files.append(file_path)

            elif cache == 'bin':
                # 策略2: 二进制缓存 - 预处理为pickle文件
                # 优点：平衡内存和性能，减少重复解码
                # 缺点：需要额外存储空间
                
                # 创建二进制缓存目录
                bin_root = os.path.join(
                    os.path.dirname(root_path_1),
                    '_bin_' + os.path.basename(root_path_1)
                )
                if not os.path.exists(bin_root):
                    os.mkdir(bin_root)
                    print('mkdir', bin_root)
                
                # 生成对应的pickle文件路径
                bin_file = os.path.join(
                    bin_root, 
                    filename.split('.')[0] + '.pkl'
                )
                
                # 如果pickle文件不存在，创建它
                if not os.path.exists(bin_file):
                    with open(bin_file, 'wb') as f:
                        # 读取原始图像并序列化
                        image_data = imageio.imread(file_path)
                        pickle.dump(image_data, f)
                    print('dump', bin_file)
                
                self.files.append(bin_file)

            elif cache == 'in_memory':
                # 策略3: 内存缓存 - 完全加载到内存
                # 优点：访问速度最快，无I/O延迟
                # 缺点：内存占用大，可能导致OOM
                
                # 直接读取并存储为张量
                image_data = tifffile.imread(file_path)
                tensor_data = torch.tensor(np.array(image_data, dtype=np.float32))
                self.files.append(tensor_data)

    def __len__(self):
        """
        返回数据集大小
        
        考虑重复因子：如果repeat=6，则每个文件被计算6次
        这在配置文件中用于数据增强和平衡小数据集
        """
        return len(self.files) * self.repeat

    def __getitem__(self, idx):
        """
        获取单个数据样本
        
        Args:
            idx (int): 样本索引
            
        Returns:
            torch.Tensor: 光场数据张量
                形状通常为 (Views, Height, Width) 或 (Views, Depth, Height, Width)
                数据类型为 float32
                
        索引处理：
            由于repeat机制，实际文件索引为 idx % len(self.files)
            这确保了数据的循环使用
        """
        # 计算实际文件索引（处理重复）
        file_idx = idx % len(self.files)
        x = self.files[file_idx]

        if self.cache == 'none':
            # 无缓存：每次从文件读取
            # 使用imageio.volread处理多维TIFF文件
            image_data = imageio.volread(x)
            return torch.tensor(np.array(image_data, dtype=np.float32))

        elif self.cache == 'bin':
            # 二进制缓存：从pickle文件读取
            with open(x, 'rb') as f:
                image_data = pickle.load(f)
            
            # 数据预处理：转置和归一化
            # 原始格式通常是 (Height, Width, Views)
            # 转换为 (Views, Height, Width)
            image_data = np.ascontiguousarray(image_data.transpose(2, 0, 1))
            tensor_data = torch.from_numpy(image_data).float() / 255
            return tensor_data

        elif self.cache == 'in_memory':
            # 内存缓存：直接返回预加载的张量
            return x


@register('paired-image-folders')
class PairedImageFolders(Dataset):
    """
    配对图像文件夹数据集
    
    用于需要两种类型数据的场景：
    1. 光场图像 + 对应的3D体积数据
    2. 不同分辨率的配对数据
    3. 噪声图像 + 清洁图像配对
    
    典型应用场景：
    - 监督学习：光场输入 + 3D体积标签
    - 去噪任务：噪声光场 + 清洁光场
    - 超分辨率：低分辨率 + 高分辨率配对
    
    数据组织结构：
    root_path_1/          # 第一类数据（如光场图像）
    ├── sample001.tif
    ├── sample002.tif
    └── ...
    
    root_path_2/          # 第二类数据（如3D体积）
    ├── sample001.tif
    ├── sample002.tif
    └── ...
    
    要求：两个文件夹中的文件名必须对应
    """
    
    def __init__(self, root_path_1, root_path_2, **kwargs):
        """
        初始化配对数据集
        
        Args:
            root_path_1 (str): 第一类数据的文件夹路径
                例如：光场图像文件夹
                
            root_path_2 (str): 第二类数据的文件夹路径
                例如：对应的3D体积数据文件夹
                
            **kwargs: 传递给ImageFolder的其他参数
                包括缓存策略、文件过滤等所有ImageFolder支持的参数
        
        设计理念：
            通过组合两个ImageFolder实例来实现配对功能
            确保两个数据集的索引完全对应
            共享相同的文件过滤和缓存策略
        """
        # 创建两个独立的ImageFolder实例
        # 使用相同的参数确保文件列表和顺序一致
        self.dataset_1 = ImageFolder(root_path_1, **kwargs)
        self.dataset_2 = ImageFolder(root_path_2, **kwargs)
        
        # 注意：这里假设两个文件夹包含相同数量的对应文件
        # 在实际使用中可能需要添加一致性检查

    def __len__(self):
        """
        返回配对数据集的大小
        
        应该等于两个子数据集的大小（假设它们相等）
        """
        return len(self.dataset_1)

    def __getitem__(self, idx):
        """
        获取配对的数据样本
        
        Args:
            idx (int): 样本索引
            
        Returns:
            tuple: (data1, data2) 配对的数据样本
                data1: 来自第一个文件夹的数据
                data2: 来自第二个文件夹的对应数据
                
        使用示例：
            在FSERE包装器中：
            lfstack, volume = self.dataset[idx]
            # lfstack 来自 root_path_1 (光场数据)
            # volume 来自 root_path_2 (3D体积数据)
        """
        return self.dataset_1[idx], self.dataset_2[idx]


# ===========================
# 设计模式和性能分析
# ===========================
"""
数据集设计分析：

1. **缓存策略对比**：
   
   | 策略 | 内存占用 | 访问速度 | 存储需求 | 适用场景 |
   |------|----------|----------|----------|----------|
   | none | 最小 | 最慢 | 原始数据 | 内存紧张 |
   | bin | 中等 | 中等 | 1.5x原始 | 平衡选择 |
   | in_memory | 最大 | 最快 | 全部在内存 | 高性能训练 |

2. **文件排序的重要性**：
   - 确保数据加载的一致性
   - 支持不同的文件命名约定
   - 便于调试和验证

3. **repeat机制的作用**：
   - 数据增强：每个样本在不同epoch中可能有不同的变换
   - 平衡数据集：处理小数据集的过拟合问题
   - 训练效率：避免频繁的数据加载器重建

4. **配对数据集的价值**：
   - 监督学习支持
   - 多模态数据处理
   - 数据一致性保证

5. **在SeReNet流程中的角色**：
   
   ```
   配置文件 → ImageFolder → SERE包装器 → DataLoader → 训练
      ↓            ↓           ↓           ↓         ↓
   指定路径 → 加载TIFF → PSF变换 → 批次化 → 模型训练
   ```

6. **性能优化考虑**：
   - 大文件处理：TIFF格式支持大尺寸光场数据
   - 内存管理：根据硬件条件选择合适的缓存策略
   - I/O优化：预处理和并行加载

7. **扩展性设计**：
   - 易于添加新的文件格式支持
   - 灵活的文件过滤和排序机制
   - 模块化的缓存策略

典型的数据流程：
1. 扫描文件夹 → 2. 文件排序和过滤 → 3. 应用缓存策略 → 4. 按需加载数据

这种设计为SeReNet提供了稳定、高效的数据基础，
支持从小规模实验到大规模生产训练的各种需求。
"""