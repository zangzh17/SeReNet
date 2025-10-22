"""
SeReNet (Self-supervised Reconstruction Network) - PyTorch实现

基于以下论文的方法：
    Zhi Lu#, Manchang Jin#, et al.,
    Physics-driven self-supervised learning for fast high-resolution robust 3D reconstruction of light-field microscopy
    Nature, Methods 2025

核心思想：
- 使用3D CNN从多视图光场图像重建3D体积
- 通过物理驱动的自监督学习训练
- 专门设计用于光场显微镜的高分辨率3D重建

联系人: ZHI LU (luzhi@tsinghua.edu.cn)
日期: 7/7/2024
"""

from argparse import Namespace
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.activation import GELU, ReLU, Sigmoid
from torch.nn.modules.conv import Conv2d, Conv3d
from torch.nn.modules.normalization import GroupNorm
import numpy as np

from models import register
import utils


class upsample3dhw(nn.Module):
    """
    自定义3D上采样模块
    
    只在空间维度(Height, Width)进行上采样，保持深度维度不变。
    这对于光场显微镜重建很重要，因为：
    1. Z方向(深度)的分辨率由PSF和物理参数决定
    2. XY方向(空间)需要超分辨率重建以提高图像质量
    
    数据流：
    输入: (B, C, D, H, W)
    输出: (B, C, D, H*scale, W*scale)
    """
    
    def __init__(self, scale):
        """
        Args:
            scale (int): 空间维度的上采样倍数
        """
        super().__init__()
        self.scale = scale

    def forward(self, x):
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量 (B, C, D, H, W)
            
        Returns:
            torch.Tensor: 上采样后的张量 (B, C, D, H*scale, W*scale)
        """
        # 使用三线性插值，但只在HW维度上采样
        # scale_factor=(1, scale, scale) 表示 (深度, 高度, 宽度) 的缩放因子
        x = torch.nn.functional.interpolate(
            x, 
            scale_factor=(1, self.scale, self.scale),
            align_corners=False,
            mode='trilinear'
        )
        return x


@register('serenet')
class SERENET(nn.Module):
    """
    SeReNet主模型类
    
    网络架构设计原理：
    1. 多视图融合：通过3D卷积融合不同角度的光场信息
    2. 逐步降维：从49个输入通道逐步减少到1个输出通道
    3. 空间上采样：在处理过程中进行2倍上采样以提高分辨率
    4. 深度保持：保持Z方向的层数不变，符合光学成像原理
    
    数据流程：
    输入光场 (B, 49, D, H, W) → 3D卷积融合 → 上采样 → 3D体积 (B, 1, D, H', W')
    """
    
    def __init__(self, inChannels, outChannels=101, negative_slope=0.1, 
                 reset_param=False, usingbias=True):
        """
        初始化SeReNet模型
        
        Args:
            inChannels (int): 输入通道数，对应光场视图数量（配置中为5）
            outChannels (int): 输出通道数，通常为Z方向的层数（默认101）
            negative_slope (float): LeakyReLU的负斜率参数
            reset_param (bool): 是否重置网络参数
            usingbias (bool): 卷积层是否使用偏置项
        """
        super().__init__()

        # ===========================
        # 主要的特征融合网络
        # ===========================
        self.fusion = nn.Sequential(
            # ========== 第一阶段：特征提取和初始融合 ==========
            # 第1层：5通道 → 64通道，提取基础特征
            nn.Conv3d(inChannels, 64, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),
            
            # 第2层：64通道 → 32通道，开始特征压缩
            nn.Conv3d(64, 32, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),
            
            # 第3层：32通道 → 32通道，特征细化
            nn.Conv3d(32, 32, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),

            # ========== 第二阶段：中级特征处理 + 第一次上采样 ==========
            # 第4层：32通道 → 16通道，进一步压缩特征
            nn.Conv3d(32, 16, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),
            
            # 第一次2倍上采样：提高空间分辨率
            upsample3dhw(2),
            
            # 第5层：16通道保持，处理上采样后的特征
            nn.Conv3d(16, 16, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),

            # ========== 第三阶段：高级特征处理 + 第二次上采样 ==========
            # 第6层：16通道 → 8通道，继续特征压缩
            nn.Conv3d(16, 8, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),
            
            # 第二次2倍上采样：进一步提高空间分辨率
            upsample3dhw(2),
            
            # 第7层：8通道保持，处理第二次上采样后的特征
            nn.Conv3d(8, 8, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),

            # ========== 第四阶段：最终重建 ==========
            # 第8层：8通道 → 4通道，准备最终输出
            nn.Conv3d(8, 4, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),
            
            # 第9层：4通道 → 1通道，生成最终的3D密度体积
            nn.Conv3d(4, 1, kernel_size=(3,3,3), stride=1, 
                     padding=(1,1,1), bias=usingbias),
            nn.LeakyReLU(negative_slope, inplace=True),
        )

        # 可选的参数重置
        if reset_param: 
            self.reset_params()
        
    def reset_params(self):
        """
        重置网络参数
        
        使用Kaiming正态分布初始化卷积层权重，这对LeakyReLU激活函数效果较好。
        对于全连接层使用小方差的正态分布初始化。
        """
        for m in self.modules():
            if isinstance(m, nn.Conv3d):
                # Kaiming初始化：适合ReLU系列激活函数
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.Linear):
                # 全连接层：小方差正态分布 + 零偏置
                m.weight.data.normal(0, 0.01)
                m.bias.data.zero_()
                
    def forward(self, inp, scale):
        """
        前向传播
        
        Args:
            inp (torch.Tensor): 输入光场数据
                形状: (B, inChannels, D, H, W)
                - B: 批次大小
                - inChannels: 视图数量（49）
                - D: 深度层数
                - H, W: 空间维度
                
            scale (float): 最终输出的缩放因子
                用于调整输出分辨率以匹配目标尺寸
                通常 scale = Nnum / scanning（从配置文件计算得出）
        
        Returns:
            训练模式: (上采样结果, 未上采样结果)
            推理模式: 上采样结果
            
        数据流程详解：
        1. 多视图光场 → 3D卷积网络 → 初步重建结果
        2. 根据scale参数进行最终插值上采样
        3. 训练时返回两个版本：便于损失计算和正则化
        """
        
        # ===========================
        # 主要的3D重建过程
        # ===========================
        # 通过fusion网络处理输入
        # inp: (B, 49, D, H, W) → buffer: (B, D, H*4, W*4)
        buffer = self.fusion(inp).squeeze(1)  # 移除通道维度

        # ===========================
        # 最终的自适应上采样
        # ===========================
        # 根据scale参数调整最终输出尺寸
        if len(buffer.shape) == 4:
            # 处理4D张量 (B, D, H, W)
            ret = F.interpolate(
                buffer, 
                size=(
                    round((inp.shape[-2]) * scale),  # 目标高度
                    round((inp.shape[-1]) * scale)   # 目标宽度
                ),
                mode='bilinear',
                align_corners=False
            ).unsqueeze(1)  # 添加通道维度: (B, 1, D, H', W')
        else:
            # 处理5D张量 (B, C, D, H, W)
            ret = F.interpolate(
                buffer, 
                size=(
                    inp.shape[-3],                      # 保持深度不变
                    round((inp.shape[-2]) * scale.item()),  # 目标高度
                    round((inp.shape[-1]) * scale.item())   # 目标宽度
                ),
                mode='trilinear',
                align_corners=False
            )

        # ===========================
        # 根据模式返回不同结果
        # ===========================
        if self.training:
            # 训练模式：返回两个版本
            # ret: 最终上采样结果，用于主要损失计算
            # buffer: 中间结果，用于正则化（确保物理合理性）
            return ret, buffer
        else:
            # 推理模式：只返回最终结果
            return ret


# ===========================
# 网络设计分析
# ===========================
"""
SeReNet的设计特点：

1. **多尺度处理**：
   - 通过两次2倍上采样，总共4倍空间分辨率提升
   - 逐步从49通道降到1通道，实现多视图融合

2. **物理约束**：
   - 保持Z方向层数不变，符合光学成像原理
   - 使用LeakyReLU确保非负输出（物理意义）

3. **自监督设计**：
   - 不需要真实的3D标签
   - 通过物理前向建模进行训练

4. **计算效率**：
   - 相对简单的网络结构
   - 适合实时或准实时处理

5. **参数分析**：
   输入: 49 × D × H × W
   ↓ (3D卷积 + 4倍空间上采样)
   输出: 1 × D × (4H) × (4W)
   
   总参数量相对较少，训练效率高

6. **与传统方法的区别**：
   - 传统：迭代优化重建
   - SeReNet：端到端神经网络重建
   - 优势：速度快，鲁棒性好
"""