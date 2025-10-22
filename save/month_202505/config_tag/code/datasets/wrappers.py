"""
datasets/wrappers.py - 光场显微镜数据包装器集合

基于以下论文的方法：
    Zhi Lu#, Manchang Jin#, et al.,
    Physics-driven self-supervised learning for fast high-resolution robust 3D reconstruction of light-field microscopy
    Nature, Methods 2025

这个文件包含了多种数据包装器，每个针对不同的网络架构和训练策略：
1. SERE: SeReNet的主要包装器（自监督学习）
2. FSERE: Full SeReNet包装器（包含真实体积数据）
3. RLN: Richardson-Lucy网络包装器
4. RLFMVCDnet: 体积对比去噪网络包装器
5. VsNetwrapper: 视觉超分辨率网络包装器

共同特点：
- 物理驱动的数据处理
- 噪声模拟以提高鲁棒性
- PSF相关的几何变换
- 数据增强策略

联系人: ZHI LU (luzhi@tsinghua.edu.cn)
日期: 7/7/2024
"""

import functools
import random
import math
from PIL import Image

import numpy as np
import torch
from torch.functional import align_tensors
from torch.utils.data import Dataset
from torchvision import transforms

from datasets import register
import utils


@register('sere-wrapper')
class SERE(object):
    """
    SeReNet数据包装器 - 自监督学习版本
    
    这是SeReNet模型的主要数据包装器，设计用于物理驱动的自监督学习。
    核心特点：
    1. 只使用光场图像，不需要真实的3D体积标签
    2. 通过PSF相关的几何变换准备输入数据
    3. 模拟真实成像条件（噪声、光子散粒噪声等）
    4. 支持多种数据增强策略
    
    数据流程：
    原始光场 → 视图选择 → 尺寸调整 → 噪声模拟 → PSF变换 → 训练样本
    """
    
    def __init__(self, dataset, randomSeed=None, inp_size=None, rand_size=None, 
                 volume_depth=None, augment=False, sample_views=13, sample_centerview=None, 
                 roi=None, M=63, Nnum=13, rand_factor=None, rand_interpolate=None, 
                 rand_galvo_voltage=None, RPN_noise=None, RGN_noise=[0,0], 
                 zspacing=None, scanning=None, psfshift=None, config=None):
        """
        初始化SeReNet数据包装器
        
        Args:
            dataset: 基础数据集，提供原始光场数据
            randomSeed: 随机种子，确保实验可重现
            inp_size: 输入图像的目标尺寸（像素）
            rand_size: 随机尺寸变化范围，用于数据增强
            volume_depth: 3D体积的深度层数
            augment: 是否启用数据增强
            sample_views: 采样的视图数量
            sample_centerview: 是否总是包含中心视图
            roi: 感兴趣区域 [y0, y1, x0, x1]
            M: 微透镜阵列参数 (63x63)
            Nnum: 光场视图网格大小 (13x13)
            rand_factor: 随机亮度变化因子
            rand_interpolate: 随机插值缩放因子
            rand_galvo_voltage: 随机振镜电压变化
            RPN_noise: 泊松噪声参数列表 [高噪声, 中噪声, 低噪声, ...]
            RGN_noise: 高斯噪声参数 [均值, 方差]
            zspacing: Z方向采样间距
            scanning: 扫描参数
            psfshift: PSF偏移量
            config: 全局配置字典
        """
        self.dataset = dataset
        self.randomSeed = randomSeed
        self.sample_views = sample_views
        self.inp_size = inp_size
        self.roi = roi
        self.augment = augment
        self.volume_depth = volume_depth
        self.Nnum = Nnum
        self.scanning = scanning
        
        # 数据增强参数
        self.rand_size = rand_size
        self.rand_galvo_voltage = rand_galvo_voltage
        self.rand_factor = rand_factor
        self.rand_interpolate = rand_interpolate
        
        # 噪声模拟参数
        self.RPN_noise = RPN_noise  # 泊松噪声（光子散粒噪声）
        self.RGN_noise = RGN_noise  # 高斯噪声（读出噪声）
        
        # PSF偏移计算
        # 根据配置选择使用预计算的PSF中心或动态计算
        self.shift = (psfshift if config.get('shiftmode') == 'psfcenterofmass' 
                     else utils.get_shift(zspacing=eval(zspacing), M=M, NA=1.4, 
                                         MLPitch=100*1e-6, depth=volume_depth, Nnum=Nnum))

        # 输入视图索引：从169个可能视图中选择的49个
        self.input_views = torch.tensor(config.get('input_views'))
        self.config = config
        
        # 设置随机种子以确保可重现性
        if randomSeed is not None:
            torch.manual_seed(randomSeed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(randomSeed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            random.seed(randomSeed)
            np.random.seed(randomSeed)
            

    def __getitem__(self, idx):
        """
        获取单个训练样本
        
        Args:
            idx: 样本索引
            
        Returns:
            dict: 包含以下键值对：
                'inp': 经过PSF变换的输入数据 (C, D, H, W)
                'lf': 清洁的光场数据，用于损失计算 (C, H, W)
                
        数据处理流程：
        1. 加载原始光场数据
        2. 选择指定的视图子集
        3. 数据清洗（NaN和负值处理）
        4. 区域裁剪和尺寸调整
        5. 数据增强（亮度、缩放等）
        6. 噪声模拟（泊松噪声 + 高斯噪声）
        7. PSF相关的几何变换
        """
        
        # ===========================
        # 1. 数据加载和初步处理
        # ===========================
        # 从基础数据集加载光场数据
        lfstack = self.dataset[idx]
        
        # 选择配置中指定的视图子集（49个视图）
        lfstack = lfstack[self.input_views, :, :]
        
        # 数据清洗：处理数值异常
        lfstack[lfstack.isnan()] = 0  # NaN值设为0
        lfstack[lfstack < 0] = 0      # 负值设为0（符合物理意义）

        # 计算缩放因子：用于后续的尺寸匹配
        scale = self.Nnum / self.scanning

        # 记录最大值用于归一化（未使用）
        lfstack_max = lfstack.max()

        # ===========================
        # 2. 空间裁剪和尺寸调整
        # ===========================
        # ROI裁剪：如果指定了感兴趣区域
        if self.roi is not None:
            lfstack = lfstack[:, self.roi[0]:self.roi[1], self.roi[2]:self.roi[3]]

        # 随机尺寸变化：数据增强策略
        hw_scale = (1. if self.rand_size is None 
                   else torch.rand(1).item() * (1 - self.rand_size) + self.rand_size)

        # 随机裁剪到目标尺寸
        if self.inp_size is not None:
            h, w = round(self.inp_size * hw_scale), round(self.inp_size * hw_scale)
            h0 = random.randint(0, lfstack.shape[1] - h)
            w0 = random.randint(0, lfstack.shape[2] - w)
            lfstack = lfstack[:, h0:h0+h, w0:w0+w]

        # ===========================
        # 3. 数据增强
        # ===========================
        # 随机亮度调整
        if self.rand_factor is not None:
            rand_factor = (torch.rand(1).item() * (1 - self.rand_factor) + 
                          self.rand_factor)
            lfstack = lfstack * rand_factor
            
        # 随机插值缩放：模拟不同的成像条件
        if self.rand_interpolate is not None:
            rand_interpolate = (torch.rand(1).item() * (1 - self.rand_interpolate) + 
                               self.rand_interpolate)
            lfstack = torch.nn.functional.interpolate(
                lfstack.unsqueeze(0), 
                scale_factor=rand_interpolate, 
                align_corners=False, 
                mode='bilinear'
            ).squeeze(0)

        # 保存清洁版本用于损失计算
        lfstack_clean = lfstack.clone()

        # ===========================
        # 4. 噪声模拟
        # ===========================
        # 模拟真实显微镜的噪声特性，提高模型鲁棒性
        
        if_RPN_seed = random.random()
        k = 1
        
        # 泊松噪声模拟（光子散粒噪声）
        if self.RPN_noise is not None:
            if if_RPN_seed < 0.8:  # 80%概率添加噪声
                N, h, w = lfstack.shape
                
                # 随机选择光子数水平
                target_photon = self.RPN_noise[
                    torch.multinomial(torch.ones(len(self.RPN_noise)), 1)
                ]
                target_photon = target_photon * (torch.rand(1).item() * 2 + 1)
                
                # 根据图像强度计算泊松参数
                intensity = np.percentile(lfstack[0, :, :], 99.9) + 1e-9
                beta = target_photon / max(intensity - self.scmosOffset, 1e-4)
                
                if beta * k < 1:
                    # 应用泊松噪声
                    lfstack_ = torch.poisson(lfstack * beta) * k
                    lfstack = lfstack_ + (1 - k * beta) * self.RGN_noise[0]
                    lfstack_clean = (lfstack_clean * beta * k + 
                                    (1 - k * beta) * self.RGN_noise[0])
                    
        # 高斯噪声模拟（读出噪声）
        lfstack = lfstack + torch.randn(lfstack.shape) * (self.RGN_noise[1]) ** 0.5

        # ===========================
        # 5. PSF相关的几何变换
        # ===========================
        # 计算实际的PSF偏移
        shift = self.shift / scale
        
        # 应用PSF相关的滚动和移位变换
        # 这是SeReNet的核心：将2D光场数据转换为3D输入
        inp = utils.rolldim_shiftgridsample(lfstack, shift)  # [C, D, H, W]

        return {
            'inp': inp,        # PSF变换后的输入数据
            'lf': lfstack_clean,  # 清洁的光场数据（用于损失计算）
        }

    def __len__(self):
        return len(self.dataset)


@register('fsere-wrapper')
class FSERE(object):
    """
    Full SeReNet数据包装器 - 监督学习版本
    
    与SERE的主要区别：
    1. 包含真实的3D体积数据作为监督信号
    2. 用于有标签数据的训练或验证
    3. 支持体积数据的同步处理和增强
    
    适用场景：
    - 有真实3D标签的数据集
    - 模型验证和性能评估
    - 半监督学习中的有标签部分
    """
    
    def __init__(self, dataset, randomSeed=None, inp_size=None, volume_depth=None, 
                 augment=False, sample_views=13, sample_centerview=None, roi=None, 
                 M=63, Nnum=13, rand_factor=None, RPN_noise=None, RGN_noise=[0,0], 
                 zspacing=None, scanning=None, psfshift=None, config=None):
        """
        初始化Full SeReNet数据包装器
        
        参数含义与SERE基本相同，主要区别是处理包含体积数据的数据集
        """
        self.dataset = dataset
        self.randomSeed = randomSeed
        self.sample_views = sample_views
        self.inp_size = inp_size
        self.roi = roi
        self.augment = augment
        self.volume_depth = volume_depth
        self.Nnum = Nnum
        self.scanning = scanning
        self.rand_factor = rand_factor
        self.RPN_noise = RPN_noise
        self.RGN_noise = RGN_noise
        
        # PSF偏移计算
        self.shift = (psfshift if config.get('shiftmode') == 'psfcenterofmass' 
                     else utils.get_shift(zspacing=eval(zspacing), M=M, NA=1.4, 
                                         MLPitch=100*1e-6, depth=volume_depth, Nnum=Nnum))
        
        self.input_views = torch.tensor(config.get('input_views'))
        self.config = config

        # 随机种子设置
        if randomSeed is not None:
            torch.manual_seed(randomSeed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(randomSeed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            random.seed(randomSeed)
            np.random.seed(randomSeed)
            

    def __getitem__(self, idx):
        """
        获取包含体积数据的训练样本
        
        Returns:
            dict: 包含以下键值对：
                'inp': PSF变换后的输入数据
                'lf': 清洁的光场数据
                'volume': 真实的3D体积数据（监督信号）
        """
        
        # ===========================
        # 数据加载：光场 + 体积
        # ===========================
        lfstack, volume = self.dataset[idx]
        
        # 选择指定视图并清理数据
        lfstack = lfstack[self.input_views, :, :]
        lfstack[lfstack.isnan()] = 0
        volume[volume.isnan()] = 0
        lfstack[lfstack < 0] = 0
        volume[volume < 0] = 0

        scale = self.Nnum / self.scanning

        # ===========================
        # 同步的ROI裁剪
        # ===========================
        # 光场和体积数据需要保持空间对应关系
        if self.roi is not None:
            lfstack = lfstack[:, self.roi[0]:self.roi[1], self.roi[2]:self.roi[3]]
            volume = volume[:, 
                           self.roi[0]*scale:self.roi[1]*scale, 
                           self.roi[2]*scale:self.roi[3]*scale]

        # ===========================
        # 同步的尺寸调整
        # ===========================
        if self.inp_size is not None:
            h, w = self.inp_size, self.inp_size
            H, W = round(h * scale), round(w * scale)
            
            # 确保裁剪位置是扫描参数的倍数（保持空间对齐）
            h0 = random.randint(0, lfstack.shape[1] - h) // self.scanning * self.scanning
            w0 = random.randint(0, lfstack.shape[2] - w) // self.scanning * self.scanning

            H0, W0 = round(h0 * scale), round(w0 * scale)
            
            # 同步裁剪
            lfstack = lfstack[:, h0:h0+h, w0:w0+w]
            volume = volume[:, H0:H0+H, W0:W0+W]

        # ===========================
        # 同步的数据增强
        # ===========================
        if self.rand_factor is not None:
            rand_factor = (torch.rand(1).item() * (1 - self.rand_factor) + 
                          self.rand_factor)
            lfstack = lfstack * rand_factor
            volume = volume * rand_factor  # 体积数据同步缩放

        lfstack_clean = lfstack.clone()

        # ===========================
        # 噪声模拟（仅对光场数据）
        # ===========================
        # 注意：噪声只添加到光场数据，体积数据保持清洁
        if_RPN_seed = random.random()
        k = 1
        
        if self.RPN_noise is not None:
            if if_RPN_seed < 0.8:
                N, h, w = lfstack.shape
                target_photon = self.RPN_noise[
                    torch.multinomial(torch.ones(len(self.RPN_noise)), 1)
                ]
                target_photon = target_photon * (torch.rand(1).item() * 2 + 1)
                
                intensity = np.percentile(lfstack[0, :, :], 99.9) + 1e-9
                beta = target_photon / max(intensity - self.scmosOffset, 1e-4)
                
                if beta * k < 1:
                    lfstack_ = torch.poisson(lfstack * beta) * k
                    lfstack = lfstack_ + (1 - k * beta) * self.RGN_noise[0]
                    lfstack_clean = (lfstack_clean * beta * k + 
                                    (1 - k * beta) * self.RGN_noise[0])
                    
        lfstack = lfstack + torch.randn(lfstack.shape) * (self.RGN_noise[1]) ** 0.5

        # PSF变换
        shift = self.shift / scale
        inp = utils.rolldim_shiftgridsample(lfstack, shift)

        return {
            'inp': inp,
            'lf': lfstack_clean,
            'volume': volume,  # 额外的体积监督信号
        }

    def __len__(self):
        return len(self.dataset)


@register('rlnet-wrapper')
class RLN(object):
    """
    Richardson-Lucy网络数据包装器
    
    专门用于Richardson-Lucy反卷积网络的数据预处理：
    1. 重点是归一化策略和数据预处理
    2. 输入是平均光场投影而非多视图数据
    3. 适用于传统的反卷积重建方法
    """
    
    def __init__(self, dataset, randomSeed=None, inp_size=None, volume_depth=None, 
                 augment=False, roi=None, normalize_low=None, normalize_high=None, 
                 normalize_clamp=None, Nnum=13, rand_factor=None, RPN_noise=None, 
                 RGN_noise=[0,0], scanning=None, psfshift=None, config=None):
        """
        初始化Richardson-Lucy网络包装器
        
        Args:
            normalize_low: 归一化的低百分位数
            normalize_high: 归一化的高百分位数  
            normalize_clamp: 是否将归一化结果限制在[0,1]
        """
        self.dataset = dataset
        self.randomSeed = randomSeed
        self.inp_size = inp_size
        self.roi = roi
        self.augment = augment
        
        # 归一化参数
        self.normalize_low = normalize_low
        self.normalize_high = normalize_high
        self.normalize_clamp = normalize_clamp
        
        self.volume_depth = volume_depth
        self.Nnum = Nnum
        self.scanning = scanning
        self.rand_factor = rand_factor
        self.RPN_noise = RPN_noise
        self.RGN_noise = RGN_noise
        
        self.shift = (psfshift if config.get('shiftmode') == 'psfcenterofmass' 
                     else None)
        self.input_views = torch.tensor(config.get('input_views'))
        self.config = config

        if randomSeed is not None:
            torch.manual_seed(randomSeed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(randomSeed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            random.seed(randomSeed)
            np.random.seed(randomSeed)

    def __getitem__(self, idx):
        """
        为Richardson-Lucy网络准备数据
        
        主要特点：
        1. 使用百分位数归一化
        2. 输入是平均光场投影
        3. 输出包含体积监督信号
        """
        
        lfstack, volume = self.dataset[idx]
        lfstack[lfstack.isnan()] = 0
        lfstack[lfstack < 0] = 0

        scale = self.Nnum / self.scanning

        # ===========================
        # 百分位数归一化
        # ===========================
        lfstack_min = 0
        volume_min = 0
        
        if self.normalize_low is not None:
            lfstack_min = np.percentile(lfstack, self.normalize_low)
            volume_min = np.percentile(volume, self.normalize_low)

        if self.normalize_high is not None:
            lfstack_max = np.percentile(lfstack, self.normalize_high)
            volume_max = np.percentile(volume, self.normalize_high)
        else:
            lfstack_max = np.percentile(lfstack, 99.9)
            volume_max = np.percentile(volume, 99.9)

        # 同步裁剪
        if self.inp_size is not None:
            h, w = self.inp_size, self.inp_size
            H, W = round(h * scale), round(w * scale)
            h0 = random.randint(0, lfstack.shape[1] - h) // self.scanning * self.scanning
            w0 = random.randint(0, lfstack.shape[2] - w) // self.scanning * self.scanning

            H0, W0 = round(h0 * scale), round(w0 * scale)
            lfstack = lfstack[:, h0:h0+h, w0:w0+w]
            volume = volume[:, H0:H0+H, W0:W0+W]

        # 归一化处理
        lfstack = (lfstack - lfstack_min) / (1e-3 + lfstack_max - lfstack_min)
        volume = (volume - volume_min) / (1e-3 + volume_max - volume_min)

        # 数值稳定性处理
        lfstack[torch.isnan(lfstack)] = 0
        lfstack[torch.isinf(lfstack)] = 0
        volume[torch.isnan(volume)] = 0
        volume[torch.isinf(volume)] = 0

        if self.normalize_clamp is not None:
            lfstack = lfstack.clamp(0, 1)
            volume = volume.clamp(0, 1)

        # ===========================
        # 特殊的输入准备：平均投影
        # ===========================
        lfinp = lfstack[self.input_views, :, :]
        shift = self.shift / scale
        inp = utils.rolldim_shiftgridsample(lfinp, shift)  # [C, D, H, W]
        
        # 关键区别：对多视图进行平均
        inp = inp.mean(dim=0, keepdim=False)  # [D, H, W]
        
        # 上采样到体积分辨率
        inp = torch.nn.functional.interpolate(
            inp.unsqueeze(0), 
            size=(volume.shape[-2], volume.shape[-1]), 
            mode='bilinear', 
            align_corners=False
        ).squeeze(0)

        return {
            'inp': inp,     # 平均投影输入
            'volume': volume,  # 体积监督信号
        }

    def __len__(self):
        return len(self.dataset)


@register('rlfm-vcdnet')
class RLFMVCDnet(object):
    """
    光场显微镜体积对比去噪网络包装器
    
    专注于：
    1. 基本的归一化和预处理
    2. 简单的数据增强
    3. 体积对比学习的数据准备
    """
    
    def __init__(self, dataset, randomSeed=None, inp_size=None, augment=False, 
                 volume_depth=None, sample_q=None, noise=None, RPN_noise=None, 
                 RGN_noise=[0,0], Nnum=None, scanning=None, roi=None, 
                 normalize_mode='percentile', normalize_low=None, normalize_high=None, 
                 normalize_clamp=None, config=None):
        """
        初始化体积对比去噪网络包装器
        
        Args:
            sample_q: 采样相关参数
            normalize_mode: 归一化模式 ('percentile' 或其他)
        """
        self.dataset = dataset
        self.randomSeed = randomSeed
        self.inp_size = inp_size
        self.augment = augment
        self.sample_q = sample_q
        
        # 归一化函数选择
        self.normalize_fn = (utils.normalize_percentile if normalize_mode == 'percentile' 
                           else utils.normalize)
        self.normalize_low = normalize_low
        self.normalize_high = normalize_high
        self.normalize_clamp = normalize_clamp
        
        # 噪声参数
        self.noise = noise
        self.RPN_noise = RPN_noise
        self.RGN_noise = RGN_noise
        self.roi = roi
        
        if randomSeed is not None:
            torch.manual_seed(randomSeed)

    def __getitem__(self, idx):
        """
        为体积对比去噪网络准备数据
        
        特点：
        1. 简化的数据处理流程
        2. 基于百分位数的归一化
        3. 自动计算缩放因子
        """
        
        lfstack, volume = self.dataset[idx]
        
        # 基本清理
        lfstack[torch.isnan(lfstack)] = 0
        volume[torch.isnan(volume)] = 0
        
        # 归一化边界计算
        lfstack_min = 0
        volume_min = 0
        
        if self.normalize_low is not None:
            lfstack_min = np.percentile(lfstack, self.normalize_low)
            volume_min = np.percentile(volume, self.normalize_low)

        if self.normalize_high is not None:
            lfstack_max = np.percentile(lfstack, self.normalize_high)
            volume_max = np.percentile(volume, self.normalize_high)
        else:
            lfstack_max = np.percentile(lfstack, 99.9)
            volume_max = np.percentile(volume, 99.9)

        # 自动计算缩放因子
        scale = volume.shape[-1] / lfstack.shape[-1]

        # 随机裁剪
        if self.inp_size is not None:
            h, w = self.inp_size, self.inp_size
            H, W = round(h * scale), round(w * scale)
            h0 = random.randint(0, lfstack.shape[1] - h)
            w0 = random.randint(0, lfstack.shape[2] - w)

            H0, W0 = round(h0 * scale), round(w0 * scale)
            lfstack = lfstack[:, h0:h0+h, w0:w0+w]
            volume = volume[:, H0:H0+H, W0:W0+W]

        # 归一化
        lfstack = (lfstack - lfstack_min) / (1e-3 + lfstack_max - lfstack_min)
        volume = (volume - volume_min) / (1e-3 + volume_max - volume_min)

        # 数值稳定性
        lfstack[torch.isnan(lfstack)] = 0
        lfstack[torch.isinf(lfstack)] = 0
        volume[torch.isnan(volume)] = 0
        volume[torch.isinf(volume)] = 0

        if self.normalize_clamp is not None:
            lfstack = lfstack.clamp(0, 1)
            volume = volume.clamp(0, 1)

        return {
            'inp': lfstack,   # 原始光场输入
            'volume': volume,  # 体积监督信号
        }

    def __len__(self):
        return len(self.dataset)


@register('vsnet-wrapper')
class VsNetwrapper(object):
    """
    视觉超分辨率网络包装器
    
    专门用于光场超分辨率任务：
    1. 下采样输入，高分辨率目标
    2. 模拟超分辨率重建场景
    3. 特殊的噪声处理策略
    """
    
    def __init__(self, dataset, randomSeed=None, inp_size=None, augment=False, 
                 normalize_mode=None, normalize_low_high=[10.0, 99.99], roi=None, 
                 scmosOffset=0, Nnum=13, rand_factor=None, RPN_noise=None, 
                 RGN_noise=[0,0], scanning=None, config=None):
        """
        初始化视觉超分辨率网络包装器
        
        Args:
            scmosOffset: sCMOS相机的偏移量
            normalize_low_high: 归一化的百分位数范围
        """
        self.dataset = dataset
        self.randomSeed = randomSeed
        self.inp_size = inp_size
        self.roi = roi
        self.augment = augment
        self.Nnum = Nnum
        self.scanning = scanning
        self.rand_factor = rand_factor
        self.RPN_noise = RPN_noise
        self.RGN_noise = RGN_noise
        
        # 归一化和相机参数
        self.normalize_mode = normalize_mode
        self.normalize_low_high = normalize_low_high
        self.config = config
        self.scmosOffset = scmosOffset

        if randomSeed is not None:
            torch.manual_seed(randomSeed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(randomSeed)
                torch.backends.cudnn.deterministic = True
                torch.backends.cudnn.benchmark = False
            random.seed(randomSeed)
            np.random.seed(randomSeed)

    def __getitem__(self, idx):
        """
        为超分辨率网络准备数据
        
        关键特点：
        1. 3倍下采样创建低分辨率输入
        2. 保留高分辨率目标
        3. 模拟超分辨率重建任务
        """
        
        lfstack = self.dataset[idx]
        
        # 基本处理
        lfstack[lfstack.isnan()] = 0
        lfstack[lfstack < 0] = 0
        lfstack = lfstack - self.scmosOffset  # 去除相机偏移

        # 特殊的尺寸处理：为3倍下采样准备
        if self.inp_size is not None:
            h, w = self.inp_size, self.inp_size
            H, W = round(h * 3), round(w * 3)  # 3倍高分辨率
            H0 = random.randint(0, lfstack.shape[1] - H)
            W0 = random.randint(0, lfstack.shape[2] - W)
            lfstack = lfstack[:, H0:H0+H, W0:W0+W]

        # 数据增强
        if self.rand_factor is not None:
            rand_factor = (torch.rand(1).item() * (1 - self.rand_factor) + 
                          self.rand_factor)
            lfstack = lfstack * rand_factor

        # 保存高分辨率版本作为目标
        lfstack_clean = lfstack.clone()

        # ===========================
        # 关键：3倍下采样创建低分辨率输入
        # ===========================
        lfstack = lfstack[:, 1::3, 1::3]  # 每3个像素取1个

        # 噪声模拟（针对下采样后的数据）
        if_RPN_seed = random.random()
        k = 1
        
        if self.RPN_noise is not None:
            if if_RPN_seed < 0.8:
                N, h, w = lfstack.shape
                target_photon = self.RPN_noise[
                    torch.multinomial(torch.ones(len(self.RPN_noise)), 1)
                ]
                target_photon = target_photon * (torch.rand(1).item() * 2 + 1)
                
                # 使用中心视图计算强度
                intensity = np.percentile(lfstack[N//2, :, :], 99.9) + 1
                beta = target_photon / max(intensity, 1)
                
                if beta * k < 1:
                    lfstack_ = torch.poisson(lfstack * beta) * k
                    lfstack = lfstack_ + (1 - k * beta) * self.RGN_noise[0]
                    lfstack_clean = (lfstack_clean * beta * k + 
                                    (1 - k * beta) * self.RGN_noise[0])
                    
        lfstack = lfstack + torch.randn(lfstack.shape) * (self.RGN_noise[1]) ** 0.5

        return {
            'inp': lfstack,        # 低分辨率输入
            'gt': lfstack_clean,   # 高分辨率目标
        }

    def __len__(self):
        return len(self.dataset)


# ===========================
# 设计模式总结和分析
# ===========================
"""
数据包装器设计分析：

1. **统一接口**：
   - 所有包装器都实现 __init__, __getitem__, __len__
   - 使用 @register 装饰器自动注册
   - 支持配置驱动的参数传递

2. **模块化设计**：
   - 每个包装器针对特定的网络架构
   - 共享通用的数据处理函数
   - 独立的噪声模拟和增强策略

3. **物理驱动**：
   - PSF相关的几何变换
   - 真实噪声模型（泊松 + 高斯）
   - 光学参数的正确处理

4. **灵活的数据流**：
   - 支持自监督（SERE）和监督（FSERE）学习
   - 不同的输入预处理策略
   - 多样的数据增强方法

5. **实验友好**：
   - 随机种子控制确保可重现性
   - 丰富的参数配置选项
   - 调试和验证功能

在SeReNet项目中的价值：
- 提供了完整的数据处理工具链
- 支持多种网络架构的对比实验
- 实现了物理一致的数据增强
- 便于扩展到新的网络架构
"""