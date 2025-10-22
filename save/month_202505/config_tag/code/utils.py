# (SeReNet) toolbox 
# The Code is created based on the method described in the following paper
#       Zhi Lu#, Manchang Jin#, et al.,
#       Physics-driven self-supervised learning for fast high-resolution robust 3D reconstruction of light-field microscopy
#       Nature, Methods 2025
# Contact: ZHI LU (luzhi@tsinghua.edu.cn)
# Date: 7/7/2024
import os
import time
import shutil
import math

import torch
import torch.nn as nn
import numpy as np
from torch.optim import SGD, Adam, AdamW
from torch.utils.tensorboard import SummaryWriter
# from scripts.imresizend import *
from PIL import Image
import torch.nn.functional as F
from torch.fft import *
# import taichi as ti
from typing import List, Optional, Tuple, Union
import torchvision
from collections import namedtuple

Tensor = torch.tensor

cmap = [[0 ,0 ,0],
 [0,0,255],
 [255,0,255],
 [255,0,0],
 [255,255,0],
 [255,255,255]]
cmap = torch.tensor(cmap,dtype=torch.float32).unsqueeze(0).unsqueeze(1)
cmap = torch.nn.functional.interpolate(cmap, size=[256,3],mode='bilinear',align_corners=True)
cmap = cmap.squeeze()
cmap = cmap.type(torch.uint8)

def normalize(im):  
    assert im.dtype in [np.uint8, np.uint16]
    
    x = im.astype(np.float32)
    max_ = 255. if im.dtype == np.uint8 else 65536.
    # x = x / (max_ / 2.) - 1.
    x = x / (max_)
    return x

def normalize_percentile(im, low=0.2, high=99.8):
    p_low  = np.percentile(im, low)
    p_high = np.percentile(im, high)

    eps = 1e-3
    x = (im - p_low) / (p_high - p_low + eps)
    # print('%.2f-%.2f' %  (np.min(x), np.max(x)))
    return x

def tv_3d_loss(volume):
    gv = list(torch.gradient(volume.squeeze(), dim=[-3,-2,-1]) )
    loss = sum([( gv[ii].abs()  ).mean() for ii in range(len(gv)) ])
    return loss 

def tv_2d_loss(volume):
    gv = list(torch.gradient(volume.squeeze(), dim=[-2,-1]) )
    loss = sum([( gv[ii].abs()  ).mean() for ii in range(len(gv)) ])
    return loss 

"""
utils.py - SeReNet核心物理仿真函数

这些函数实现了光场显微镜的物理建模，是SeReNet物理驱动自监督学习的核心：
1. 损失函数：考虑噪声模型的负对数似然损失
2. 光场成像：3D体积到2D光场的物理仿真
3. PSF处理：点扩散函数的几何计算和质心提取

物理原理：
- 光场显微镜通过微透镜阵列捕获不同角度的光线
- PSF(点扩散函数)描述了点光源在成像系统中的响应
- 3D体积通过PSF卷积生成2D光场图像
- 噪声模型考虑了真实成像条件下的泊松和高斯噪声
"""

import torch
import torch.nn.functional as F
import numpy as np
from torch.fft import fftn, ifftn, fft2, ifft2, fftshift, ifftshift


class NLLMPGLoss(torch.nn.Module):
    """
    负对数似然混合泊松-高斯损失函数 (Negative Log-Likelihood Mixed Poisson-Gaussian Loss)
    
    这是SeReNet中的核心损失函数，专门设计用于处理光学显微镜中不可避免的MPG噪声模型。
    
    光学显微镜噪声的物理本质：
    在光学显微镜成像中，噪声通常由混合泊松-高斯(MPG)分布特征化，其中泊松分量占主导地位。
    这种噪声是不可避免的，包含两个主要来源：
    
    1. **泊松噪声（主导）**：
       - 来源：光子计数的量子噪声（光子散粒噪声）
       - 特性：方差等于均值，与信号强度成正比
       - 物理原理：光子到达是随机的泊松过程
       
    2. **高斯噪声（次要）**：
       - 来源：相机的读出噪声、暗电流、电子学噪声
       - 特性：方差恒定，与信号强度无关
       - 物理原理：电子器件的热噪声和放大噪声
    
    MPG分布的数学模型：
    观测值 Y = Poisson(λ) + Gaussian(μ, σ²)
    其中 λ 是真实信号强度，(μ, σ²) 是高斯噪声参数
    
    为什么需要专门的损失函数：
    - 传统的L1/L2损失假设高斯噪声，不适合泊松主导的MPG噪声
    - 最大似然估计需要正确的概率模型
    - MPG模型更准确地反映了光学成像的物理现实
    """
    
    def __init__(self, miu=120, var=256):
        """
        初始化MPG损失函数
        
        Args:
            miu (float): 高斯分量的均值偏移
                - 物理意义：相机的基线偏移（暗电流、偏置电压等）
                - 在配置中通常设为0，表示已经过暗电流校正
                
            var (float): 高斯分量的方差
                - 物理意义：读出噪声的强度
                - 泊松分量的方差由信号强度自动决定
                - 在MPG模型中，这是固定的高斯噪声部分
        
        MPG分布的数值实现策略：
        由于MPG分布没有解析形式的概率密度函数，需要使用数值方法：
        1. 对高斯分量进行采样
        2. 对每个采样点计算泊松概率
        3. 加权积分得到总概率
        
        这种方法能够准确捕捉泊松主导的MPG噪声特性。
        """
        super(NLLMPGLoss, self).__init__()
        self.miu = miu
        self.var = var
        self.sigma = int(var ** 0.5)
        
        # ===========================
        # 高斯分布的数值近似
        # ===========================
        if self.sigma < 1:
            # 低噪声情况：使用单点近似
            self.x_range = torch.tensor([0.], dtype=torch.float32)
            self.weight = torch.tensor([1.], dtype=torch.float32)
        else:
            # 高噪声情况：多点数值积分
            # 采样点数：确保足够的精度，但限制计算复杂度
            gaussian_sample_steps = min(self.sigma * 6 + 1, 16 * 6 + 1)
            
            # 在±3σ范围内均匀采样
            self.x_range = torch.linspace(-3 * self.sigma, 3 * self.sigma, 
                                        steps=gaussian_sample_steps)
            
            # 计算高斯概率密度函数值
            pdf = torch.exp(-0.5 * (self.x_range / self.sigma).pow(2))
            
            # 归一化为概率权重
            self.weight = pdf / pdf.sum()

    def forward(self, input, target):
        """
        计算混合泊松-高斯分布的负对数似然损失
        
        Args:
            input (torch.Tensor): 模型预测的信号强度（泊松参数λ）
            target (torch.Tensor): 实际观测值（受MPG噪声污染）
            
        Returns:
            torch.Tensor: NLL-MPG损失值
            
        MPG分布的似然计算：
        对于观测值y和真实信号λ，MPG分布的概率为：
        P(y|λ) = ∫ Poisson(y-g|λ) × Gaussian(g|μ,σ²) dg
        
        由于这个积分没有解析解，使用数值积分：
        P(y|λ) ≈ ∑ᵢ Poisson(y-gᵢ|λ) × wᵢ
        其中 gᵢ 是高斯分量的采样点，wᵢ 是对应的权重
        
        这种方法准确地建模了泊松主导的MPG噪声特性。
        """
        
        # ===========================
        # MPG分布的数值积分准备
        # ===========================
        # input是泊松参数λ（真实信号强度）
        # 对每个高斯采样点，泊松参数保持不变
        wdf = (input.unsqueeze(-1) + self.x_range.to(input.device) * 0).clamp(min=0)
        
        # target是观测值y，需要减去高斯分量的采样值
        # 得到泊松分量应该产生的计数值
        x = (target.unsqueeze(-1) - self.miu + self.x_range.to(input.device)).clamp(min=0)

        # ===========================
        # 泊松分布的对数概率密度函数
        # ===========================
        # 对于泊松分布 Poisson(k|λ)：
        # log P(k|λ) = k*log(λ) - λ - log(k!)
        # 
        # 使用斯特林近似处理阶乘：
        # log(k!) ≈ k*log(k) - k + 0.5*log(2πk)
        #
        # 这是MPG模型中泊松分量（主导分量）的贡献
        neg_poissonnlllossvec = (
            -0.5 * torch.log(2 * torch.pi * x + 1e-8) +    # 斯特林近似常数项
            x * torch.log(wdf + 1e-8) -                     # k*log(λ)：泊松核心项
            x * torch.log(x + 1e-8) -                       # -k*log(k)：斯特林近似
            wdf + x                                          # -λ + k：泊松和斯特林项
        )

        # ===========================
        # MPG分布的数值积分（log-sum-exp技巧）
        # ===========================
        # 计算：log(∑ᵢ Poisson(y-gᵢ|λ) × wᵢ)
        # 其中wᵢ是高斯权重，对应 Gaussian(gᵢ|μ,σ²)
        # 
        # 使用log-sum-exp技巧确保数值稳定性：
        # log(∑ exp(xᵢ)) = max(xᵢ) + log(∑ exp(xᵢ - max(xᵢ)))
        
        max_vals = neg_poissonnlllossvec.max(dim=-1, keepdim=True).values
        
        # 在稳定化空间中计算加权和
        # 这里体现了MPG分布：泊松概率 × 高斯权重的积分
        weighted_exp_sum = (
            torch.exp(neg_poissonnlllossvec - max_vals) * 
            self.weight.to(input.device)  # 高斯分量的权重
        ).sum(-1)
        
        # 最终的负对数似然损失
        # 这是对真实MPG噪声模型的最大似然估计
        loss = (
            -torch.log(weighted_exp_sum + 1e-8) - 
            neg_poissonnlllossvec.max(dim=-1, keepdim=False).values
        )
        
        return loss.mean()

def imagingLFM(volume, psf):
    """
    从3D体积到2D光场图像的物理仿真。
    这个函数模拟了光场显微镜的成像过程，是自监督学习的物理基础。
    
    Args:
        volume (torch.Tensor): 3D密度体积
            形状: (B, 1, D, H, W)
            - B: 批次大小
            - 1: 通道数（密度标量场）
            - D: 深度层数
            - H, W: 空间维度
            
        psf (torch.Tensor): 点扩散函数
            形状: (B, A, D, h, w)
            - B: 批次大小（通常为1）
            - A: 角度视图数量
            - D: 深度层数（与volume匹配）
            - h, w: PSF的空间尺寸
            
    Returns:
        torch.Tensor: 2D光场图像
            形状: (B, A, H, W)
            每个(A, H, W)对应一个完整的光场图像
            
    物理原理：
    1. 3D体积中的每个深度层通过对应的PSF进行卷积
    2. 所有深度层的贡献在空间域中叠加
    3. 结果是不同角度视图下的2D投影图像
    
    数学表示：
    I(u,v,x,y) = ∑_z ρ(x,y,z) * PSF(u,v,x,y,z)
    其中 (u,v) 是角度坐标，(x,y) 是空间坐标，z 是深度坐标
    """
    # 调用3D模糊函数并在深度维度求和
    # blurringLFM 处理每个深度层的PSF卷积
    # sum(-3) 在深度维度（第-3维）求和，实现体积积分
    return blurringLFM(volume, psf).sum(-3)


def imagingLFMFFT3(volume, psf):
    """
    基于FFT的3D光场显微镜成像仿真 - FFT优化版本
    使用频域卷积代替空域卷积，特别适合大核卷积操作。
    
    注意：这个版本直接在深度维度求和，不返回中间的3D结果
    """
    shapevolume = volume.shape
    shapepsf = psf.shape
    
    # ===========================
    # 数据填充以避免卷积边界效应
    # ===========================
    # 为volume添加填充，确保卷积结果尺寸正确
    volume = F.pad(volume, 
        [(i//2*2+1-i)*j for i in shapevolume[-1:-3:-1] for j in [0,1]], 
        "constant", 0)
    volume = F.pad(volume, 
        tuple([i//2 for i in shapepsf[-1:-3:-1] for j in range(2)]),
        "constant", 0)
    
    # 为PSF添加对应的填充
    psf = F.pad(psf, 
        tuple([i//2 for i in shapevolume[-1:-3:-1] for j in range(2)]),
        "constant", 0)
    
    # ===========================
    # 3D FFT卷积计算
    # ===========================
    # 将空间域数据转换到频域
    volume_fft = fftn(ifftshift(volume, dim=(-3, -2, -1)), dim=(-3, -2, -1))
    
    # PSF需要翻转深度维度（卷积的数学定义）
    psf_fft = fftn(ifftshift(psf.flip(-3), dim=(-3, -2, -1)), dim=(-3, -2, -1))
    
    # 频域相乘等价于空域卷积
    conv_result = volume_fft * psf_fft
    
    # 在深度维度求和（体积积分）
    sumupXG1 = conv_result.sum(-3, keepdim=False) / shapepsf[-3]
    
    # 转换回空域并裁剪到原始尺寸
    ret = fftshift(ifftn(sumupXG1, dim=(-2, -1)), dim=(-2, -1)).real
    
    # 裁剪到原始体积的空间尺寸
    return ret[:, ..., 
               shapepsf[-2]//2:shapepsf[-2]//2+shapevolume[-2], 
               shapepsf[-1]//2:shapepsf[-1]//2+shapevolume[-1]]

def blurringLFM(volume, psf):
    """
    光场显微镜模糊操作 - 核心卷积函数
    
    这个函数执行3D体积与PSF的完整卷积，不进行深度积分。
    用于需要保留深度信息的中间计算。
    
    Args:
        volume: 3D密度体积 (B, 1, D, H, W)
        psf: 点扩散函数 (B, A, D, h, w)
        
    Returns:
        torch.Tensor: 模糊后的体积 (B, A, D, H, W)
        保留了深度维度的完整信息
        
    实现细节：
    1. 对每个深度层独立进行2D卷积
    2. 使用FFT加速大核卷积
    3. 适当的填充和裁剪保证输出尺寸正确
    """
    shapevolume = volume.shape
    shapepsf = psf.shape
    
    # ===========================
    # 填充策略
    # ===========================
    # 为了避免循环卷积的边界效应，需要适当填充
    volume = F.pad(volume, 
        [(i//2*2+1-i)*j for i in shapevolume[-1:-3:-1] for j in [0,1]], 
        "constant", 0)
    volume = F.pad(volume, 
        tuple([i//2 for i in shapepsf[-1:-3:-1] for j in range(2)]),
        "constant", 0)
    
    psf = F.pad(psf, 
        tuple([i//2 for i in shapevolume[-1:-3:-1] for j in range(2)]),
        "constant", 0)
    
    # ===========================
    # 2D FFT卷积（对每个深度层）
    # ===========================
    # ifftshift: 将零频分量移到角落（FFT的标准预处理）
    # fft2: 在最后两个维度进行2D FFT
    # 频域相乘实现卷积
    # ifft2: 逆FFT回到空域
    # fftshift: 将零频分量移回中心
    ret = fftshift(
        ifft2(
            fft2(ifftshift(volume)) * fft2(ifftshift(psf))
        )
    ).real
    
    # 裁剪到原始尺寸
    return ret[:, ..., 
               shapepsf[-2]//2:shapepsf[-2]//2+shapevolume[-2], 
               shapepsf[-1]//2:shapepsf[-1]//2+shapevolume[-1]]


def get_shift(zspacing=0.2*1e-6, M=72.5, NA=1.4, MLPitch=100*1e-6, depth=101, Nnum=13):
    """
    计算几何光学PSF偏移
    
    基于几何光学近似计算不同深度和角度下的PSF偏移量。
    这是光场显微镜物理建模的重要组成部分。
    
    Args:
        zspacing (float): Z方向采样间距（米），通常为0.2微米
        M (float): 放大倍数，影响角度-空间映射关系
        NA (float): 数值孔径，决定系统的角度接受范围
        MLPitch (float): 微透镜间距（米），通常为100微米
        depth (int): 深度层数
        Nnum (int): 角度视图网格大小（Nnum x Nnum）
        
    Returns:
        torch.Tensor: PSF偏移数组
            形状: (Nnum^2, depth, 2)
            - Nnum^2: 所有角度视图的线性索引
            - depth: 深度层数
            - 2: (x, y) 方向的偏移量（像素单位）
            
    物理原理：
    1. 光线在不同深度处的视差与角度成正比
    2. 偏移量正比于深度偏离和角度偏离的乘积
    3. 放大倍数M影响角度到空间位置的映射
    4. 数值孔径NA限制了最大接受角度
    
    几何光学公式：
    shift_x = (u - u₀) * (z - z₀) * scale_factor
    shift_y = (v - v₀) * (z - z₀) * scale_factor
    
    其中：
    - (u, v): 角度坐标
    - (z): 深度坐标  
    - scale_factor: 几何光学缩放因子
    """
    print('geometrical optics line simplification is used')
    
    # 初始化偏移数组
    selfshift = torch.zeros(Nnum, Nnum, depth, 2)
    
    # ===========================
    # 坐标网格生成
    # ===========================
    # 生成角度和深度的坐标网格
    # 坐标原点在中心：(Nnum//2, Nnum//2, depth//2)
    shiftgrid = torch.stack(
        torch.meshgrid(
            torch.arange(Nnum) - Nnum//2,      # u坐标：角度方向1
            torch.arange(Nnum) - Nnum//2,      # v坐标：角度方向2  
            torch.arange(depth) - depth//2,    # z坐标：深度方向
            indexing='ij'
        ), 
        dim=-1
    )
    
    # ===========================
    # 物理参数计算
    # ===========================
    pixel_size = MLPitch / Nnum  # 有效像素尺寸
    xxxx = 1  # 额外的校正因子（可调参数）
    
    # 几何光学缩放因子
    # 这个公式来自光场显微镜的几何光学分析
    scale_factor = (zspacing * M**2 * 2 * NA / 
                   np.sqrt(M**2 - NA**2) / Nnum / pixel_size / xxxx)
    
    # ===========================
    # 偏移计算
    # ===========================
    # X方向偏移：u坐标 × z坐标 × 缩放因子
    selfshift[:, :, :, 0] = (shiftgrid[:, :, :, 0] * 
                            shiftgrid[:, :, :, 2] * scale_factor)
    
    # Y方向偏移：v坐标 × z坐标 × 缩放因子  
    selfshift[:, :, :, 1] = (shiftgrid[:, :, :, 1] * 
                            shiftgrid[:, :, :, 2] * scale_factor)
    
    # 重塑为线性索引格式：(Nnum*Nnum, depth, 2)
    selfshift = selfshift.reshape([-1, selfshift.size(2), selfshift.size(3)])
    
    return selfshift


def get_centerofmass(psf):
    """
    计算PSF的质心位置
    
    通过计算每个PSF的质心来确定其空间偏移量。这比几何光学近似更准确，
    因为它考虑了PSF的实际空间分布。
    
    Args:
        psf (torch.Tensor): 点扩散函数数组
            形状: (C, D, H, W)
            - C: 视图/通道数
            - D: 深度层数
            - H, W: PSF的空间尺寸
            
    Returns:
        torch.Tensor: PSF质心坐标
            形状: (C, D, 2)
            - C: 视图数
            - D: 深度层数
            - 2: (y, x) 质心坐标（相对于PSF中心的偏移）
            
    质心计算公式：
    center_x = ∑∑ x * PSF(x,y) / ∑∑ PSF(x,y)
    center_y = ∑∑ y * PSF(x,y) / ∑∑ PSF(x,y)
    
    注意：
    - 假设PSF值为非负（物理合理性）
    - 坐标原点在PSF中心：((H-1)/2, (W-1)/2)
    - 返回的是相对于中心的偏移量
    """
    C, D, H, W = psf.shape
    
    # 重塑PSF以便于计算
    psf = psf.reshape(C, D, H, W, 1)
    
    # ===========================
    # 空间坐标网格生成
    # ===========================
    # 生成以PSF中心为原点的坐标网格
    # 坐标范围：[-(H-1)/2, (H-1)/2] × [-(W-1)/2, (W-1)/2]
    hwgrid = torch.stack(
        torch.meshgrid(
            torch.arange(H) - (H-1)/2,  # y坐标
            torch.arange(W) - (W-1)/2,  # x坐标
            indexing='ij'
        ), 
        dim=-1
    ).unsqueeze(0)  # 形状: (1, H, W, 2)
    
    # 初始化质心数组
    psf_centerofmass = torch.zeros(C, D, 2)
    
    # ===========================
    # 逐通道计算质心
    # ===========================
    for c in range(C):
        # 对每个通道和深度层计算质心
        # 质心 = ∑(position × intensity) / ∑intensity
        
        # PSF强度归一化（避免除零）
        psf_sum = psf[c, :, :, :, :].sum((-3, -2), keepdim=True) + 1e-9
        
        # 加权坐标求和
        weighted_coords = psf[c, :, :, :, :] * hwgrid / psf_sum
        
        # 在空间维度求和得到质心坐标
        psf_centerofmass[c, :, :] = weighted_coords.sum((-3, -2))

    return psf_centerofmass


# todo

def rolldim_gridsample(input, new_grid):
    """
    通用的卷积维度网格采样函数
    
    这是rolldim_shiftgridsample的更通用版本，直接接受预计算的采样网格。
    适用于需要复杂几何变换或批量处理的场景。
    
    Args:
        input (torch.Tensor): 输入图像数据
            形状: [C, H, W]
            
        new_grid (torch.Tensor): 预计算的采样网格
            形状: [C*D, H, W, 2]
            已经包含了所有必要的几何变换信息
            
    Returns:
        torch.Tensor: 变换后的数据
            形状: [C, D, H, W]
            
    使用场景：
    1. 复杂的非线性几何变换
    2. 批量处理多个样本
    3. 自定义的空间变换模式
    4. 缓存采样网格以提高效率
    
    与rolldim_shiftgridsample的区别：
    - 这个函数接受预计算的网格，更灵活
    - rolldim_shiftgridsample内置了线性偏移的计算
    - 这个函数可以处理任意复杂的变换
    """
    
    # ===========================
    # 推断维度参数
    # ===========================
    C = input.shape[0]                    # 视图数量
    D = new_grid.shape[0] // C           # 深度层数（从网格尺寸推断）

    # ===========================
    # 扩展输入以匹配网格维度
    # ===========================
    # 将输入扩展到所有深度层
    # [C, H, W] → [C, D, H, W] → [C*D, 1, H, W]
    input_expanded = input.unsqueeze(1).repeat(1, D, 1, 1).view(
        -1, 1, input.shape[-2], input.shape[-1])

    # ===========================
    # 执行网格采样
    # ===========================
    # 使用预计算的网格进行采样
    inp_all = F.grid_sample(
        input_expanded,           # [C*D, 1, H, W]
        new_grid,                # [C*D, H, W, 2]
        mode='bilinear',         # 双线性插值
        align_corners=False      # 标准化坐标
    ).view(C, D, input.shape[-2], input.shape[-1])
    # 输出: [C, D, H, W]

    return inp_all

def rolldim_shiftgridsample(input, shift):
    """
    PSF偏移相关的网格采样变换 - SeReNet数据预处理的核心函数
    
    这是SeReNet中最关键的数据预处理函数之一，它实现了从2D光场图像到3D伪体积数据的转换。
    这个转换基于光场显微镜的物理原理：不同深度的物体在不同视角下会产生相应的空间偏移。
    
    物理原理：
    在光场显微镜中，由于透视效应，不同深度z处的点光源在不同角度(u,v)的视图中
    会出现在稍微不同的空间位置(x,y)。这个偏移量与深度和角度都有关系。
    
    数学表示：
    position(u,v,z) = position(u,v,z=0) + shift(u,v,z)
    
    Args:
        input (torch.Tensor): 2D光场数据
            形状: [C, H, W]
            - C: 角度视图数量（如49个视图）
            - H, W: 空间维度
            
        shift (torch.Tensor): PSF偏移量
            形状: [C, D, 2]
            - C: 角度视图数量（与input匹配）
            - D: 深度层数（如101层）
            - 2: (x, y)方向的偏移量
            
    Returns:
        torch.Tensor: 3D伪体积数据
            形状: [C, D, H, W]
            每个深度层D都是原始光场按对应偏移量变换后的结果
            
    工作流程：
    1. 为每个视角C和每个深度D生成采样网格
    2. 根据shift偏移量调整网格坐标
    3. 使用双线性插值采样生成变换后的图像
    4. 重组为3D数据结构
    
    这个函数的输出直接作为SeReNet模型的输入，使得2D→3D的重建成为可能。
    """
    
    # ===========================
    # 生成标准化坐标网格
    # ===========================
    # 创建标准的像素坐标网格，范围[-1, 1]（PyTorch grid_sample的要求）
    grid = make_coord([input.shape[-2], input.shape[-1]], flatten=False).flip(-1).unsqueeze(0).to(input.device)
    # 形状: [1, H, W, 2]，其中最后一维是(x, y)坐标
    
    # ===========================
    # 应用PSF偏移变换
    # ===========================
    # 将偏移量从像素单位转换为标准化坐标单位[-1, 1]
    # shift.view(-1, 2): [C*D, 2] - 将所有视图和深度的偏移展平
    # flip(-1): 调整坐标顺序以匹配grid_sample的(x,y)约定
    # * 2 / tensor([W, H]): 转换为[-1, 1]范围的标准化坐标
    normalized_shift = (shift.view(-1, 2).flip(-1).unsqueeze(1).unsqueeze(1) * 
                       2 / torch.tensor([input.shape[-1], input.shape[-2]], device=input.device))
    
    # 生成偏移后的采样网格
    new_grid = grid + normalized_shift  # [C*D, H, W, 2]
    
    # ===========================
    # 扩展输入数据以匹配所有深度层
    # ===========================
    # 原始输入: [C, H, W]
    # 目标: 为每个深度层D复制相同的输入图像
    # unsqueeze(1): [C, 1, H, W]
    # repeat(1, D, 1, 1): [C, D, H, W] 
    # view(-1, 1, H, W): [C*D, 1, H, W] - grid_sample需要的格式
    input_expanded = input.unsqueeze(1).repeat(1, shift.shape[1], 1, 1).view(
        -1, 1, input.shape[-2], input.shape[-1])
    
    # ===========================
    # 执行网格采样变换
    # ===========================
    # 使用双线性插值对每个深度层进行空间变换
    # F.grid_sample执行: output[n,c,h,w] = input[n,c,grid[n,h,w,1],grid[n,h,w,0]]
    # 其中grid坐标在[-1,1]范围内
    inp_all = F.grid_sample(
        input_expanded,           # [C*D, 1, H, W]
        new_grid,                # [C*D, H, W, 2]  
        mode='bilinear',         # 双线性插值
        align_corners=False      # 标准化坐标设置
    ).view(shift.shape[0], shift.shape[1], input.shape[-2], input.shape[-1])
    # 输出: [C, D, H, W]

    return inp_all


def unravel_index(index, shape):
    """
    将线性索引转换为多维索引
    
    Args:
        index (int): 线性索引值
        shape (tuple): 多维数组的形状 (dim1, dim2, ..., dimN)
        
    Returns:
        tuple: 对应的多维索引 (idx1, idx2, ..., idxN)
        
    数学原理：
    对于形状为(D1, D2, D3)的3D数组，线性索引i对应的多维索引为：
    - idx3 = i % D3
    - idx2 = (i // D3) % D2  
    - idx1 = i // (D3 * D2)
    
    使用场景：
    - 光场视图的索引转换：线性视图ID → (u, v)角度坐标
    - 3D体积的索引转换：线性像素ID → (z, y, x)体积坐标
    - 批处理数据的坐标映射
    
    示例：
    >>> unravel_index(5, (2, 3, 4))
    (0, 1, 1)  # 表示在2x3x4数组中，线性索引5对应位置[0,1,1]
    """
    out = []
    # 从最后一个维度开始处理（列优先顺序）
    for dim in reversed(shape):
        out.append(index % dim)      # 当前维度的索引
        index = index // dim         # 更新索引到更高维度
    return tuple(reversed(out))      # 恢复原始维度顺序


def ravel_multi_index(multi_index, shape):
    """
    将多维索引转换为线性索引
    
    Args:
        multi_index (tuple): 多维索引 (idx1, idx2, ..., idxN)
        shape (tuple): 多维数组的形状 (dim1, dim2, ..., dimN)
        
    Returns:
        int: 对应的线性索引值
        
    数学原理：
    对于多维索引(i1, i2, i3)和形状(D1, D2, D3)：
    linear_index = i1 * (D2 * D3) + i2 * D3 + i3
    
    使用场景：
    - 光场数据的存储优化：将(u,v)角度坐标转换为连续内存索引
    - 3D体积的线性化访问：将(z,y,x)坐标转换为线性偏移
    - 高效的数据查找和缓存
    
    示例：
    >>> ravel_multi_index((0, 1, 1), (2, 3, 4))
    5  # 多维索引[0,1,1]在2x3x4数组中对应线性索引5
    """
    out = 0
    multi_index = list(multi_index)
    
    # 按行优先顺序计算线性索引
    for dim in shape[1:]:
        out += multi_index[0]        # 添加当前维度的贡献
        out *= dim                   # 为下一维度准备乘法因子
        multi_index.pop(0)           # 移除已处理的索引
    out += multi_index[0]            # 添加最后一个维度
    return out



# ===========================
# 感知损失函数 - 高级特征匹配
# ===========================

class PerceptualLoss_rgb(torch.nn.Module):
    """
    基于VGG的RGB感知损失函数
    
    感知损失（Perceptual Loss）通过比较深度网络的特征表示来评估图像质量，
    相比像素级损失（如L1/L2），更符合人类视觉感知。在SeReNet中用作辅助损失。
    
    核心思想：
    1. 使用预训练的VGG网络提取特征
    2. 在特征空间而非像素空间比较图像
    3. 高层特征捕捉语义信息，低层特征捕捉纹理细节
    
    优势：
    - 更符合人类视觉感知
    - 能够捕捉结构和纹理信息
    - 对小的像素偏移不敏感
    - 有助于生成更真实的图像
    
    在光场显微镜中的意义：
    - 确保重建图像的视觉质量
    - 保持重要的生物结构特征
    - 补充物理损失的不足
    """
    
    def __init__(self, model_name, model_path, reduction='mean'):
        """
        初始化感知损失函数
        
        Args:
            model_name (str): VGG模型变体
                - 'vgg16_1': VGG16的第1层（64通道）
                - 'vgg16_2': VGG16的前2层（64通道）
                - 'vgg16_3': VGG16的前3层（到128通道）
                - 'vgg19_12': VGG19的前12层（到512通道）
            model_path (str): 预训练权重文件路径
            reduction (str): 损失聚合方式 ('mean' 或 'sum')
        """
        super(PerceptualLoss_rgb, self).__init__()

        # ===========================
        # VGG16变体定义
        # ===========================
        
        # VGG16第1层：基础边缘和纹理特征
        vgg16_first1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True)
        )

        # VGG16前2层：更丰富的局部特征
        vgg16_first2 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True)
        )

        # VGG16前3层：包含第一个池化层，捕捉中等尺度特征
        vgg16_first3 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
        )

        # VGG19前12层：深层语义特征，包含多个尺度
        # 这个配置捕捉从低级纹理到高级语义的完整特征层次
        vgg19_first12 = nn.Sequential(
            # Block 1: 64通道，细粒度特征
            nn.Conv2d(3, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),

            # Block 2: 128通道，中等复杂度特征
            nn.Conv2d(64, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),

            # Block 3: 256通道，复杂模式识别
            nn.Conv2d(128, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2, padding=0, dilation=1, ceil_mode=False),

            # Block 4: 512通道，高级语义特征
            nn.Conv2d(256, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)),
            nn.ReLU(inplace=True)
        )

        # 根据model_name选择对应的网络架构
        if model_name == 'vgg16_1':
            self.model = vgg16_first1
        elif model_name == 'vgg16_2':
            self.model = vgg16_first2
        elif model_name == 'vgg16_3':
            self.model = vgg16_first3
        elif model_name == 'vgg19_12':
            self.model = vgg19_first12

        # 加载预训练权重
        self.model.load_state_dict(torch.load(model_path))
        self.model.eval()  # 设置为评估模式，冻结BatchNorm和Dropout

        self.reduction = reduction

    def forward(self, input, target):
        """
        计算感知损失
        
        Args:
            input (torch.Tensor): 预测图像（模型输出）
                形状: (B, H, W) 或 (B, C, H, W)
            target (torch.Tensor): 目标图像（真实数据）
                形状: (B, H, W) 或 (B, C, H, W)
                
        Returns:
            torch.Tensor: 感知损失值
            
        处理流程：
        1. 单通道→RGB：重复通道以适配VGG输入
        2. 特征提取：通过VGG网络获取特征表示
        3. 特征比较：计算特征空间的L2距离
        4. 损失聚合：根据reduction参数聚合最终损失
        """
        
        # ===========================
        # 数据格式转换：单通道→RGB
        # ===========================
        # 光场显微镜数据通常是单通道（灰度），需要转换为RGB格式
        
        # 重排维度：(B, H, W) → (H, W, B) → (B, H, W)
        input = torch.permute(input, (1, 0, 2, 3))
        # 复制通道：(B, 1, H, W) → (B, 3, H, W)
        input = input.repeat((1, 3, 1, 1))
        
        # 目标图像做相同处理
        target = torch.permute(target, (1, 0, 2, 3))
        target = target.repeat((1, 3, 1, 1))

        # ===========================
        # 特征提取和比较
        # ===========================
        # 确保模型在正确的设备上
        self.model.to(input.device)
        
        # 通过VGG网络提取特征
        input_features = self.model(input)     # 预测图像的特征
        target_features = self.model(target)   # 目标图像的特征

        # 计算特征空间的L2距离
        l2_loss = torch.square(input_features - target_features)
        
        # ===========================
        # 损失聚合
        # ===========================
        if self.reduction == 'sum':
            return torch.sum(l2_loss)
        elif self.reduction == 'mean':
            return torch.mean(l2_loss)


class LPIPS_vgg16_single_channel(nn.Module):
    """
    学习的感知图像块相似度损失（Learned Perceptual Image Patch Similarity）
    
    LPIPS是一种更先进的感知损失，专门为单通道图像优化。它不仅使用预训练的VGG特征，
    还训练了线性层来学习如何最佳地组合不同层的特征，以更好地匹配人类感知。
    
    关键创新：
    1. **学习的权重**：通过人类感知判断数据训练线性层
    2. **单通道适配**：专门为灰度图像设计，避免通道重复的开销
    3. **多层融合**：智能组合VGG不同层的特征
    4. **感知校准**：与人类视觉感知高度相关
    
    与传统感知损失的区别：
    - 传统：简单平均或加权不同层特征
    - LPIPS：学习最优的层权重组合
    - 结果：更符合人类感知，效果更好
    
    在SeReNet中的价值：
    - 提高重建图像的视觉质量
    - 保持生物结构的视觉一致性
    - 补充物理和像素损失的不足
    """
    
    def __init__(self, pretrained=True, net='vgg', version='0.1', lpips=True, spatial=False, 
                 pnet_rand=False, pnet_tune=False, use_dropout=True, model_path=None, 
                 eval_mode=True, verbose=True):
        """
        初始化LPIPS感知损失
        
        Args:
            pretrained (bool): 是否使用预训练的线性层权重
                True: 使用人类感知判断数据训练的权重（推荐）
                False: 随机初始化权重
                
            net (str): 骨干网络类型
                'vgg': 使用VGG16作为特征提取器
                
            version (str): LPIPS版本
                '0.1': 最新版本，修复了归一化bug
                '0.0': 旧版本，包含归一化bug
                
            lpips (bool): 是否使用学习的线性层
                True: 使用LPIPS的核心创新（推荐）
                False: 简单平均各层，退化为基础感知损失
                
            spatial (bool): 是否保持空间分辨率
                False: 空间平均，输出标量损失（常用）
                True: 保持空间维度，输出损失图
                
            pnet_rand (bool): 骨干网络初始化方式
                False: 使用ImageNet预训练权重（推荐）
                True: 随机初始化
                
            pnet_tune (bool): 是否微调骨干网络
                False: 冻结骨干网络（推荐）
                True: 允许骨干网络参数更新
                
            use_dropout (bool): 线性层是否使用Dropout
                训练时推荐True，推理时自动关闭
                
            model_path (str): 自定义权重路径
                None: 使用默认的预训练权重
                
            eval_mode (bool): 是否设置为评估模式
                True: 推理模式（推荐）
                False: 训练模式
                
            verbose (bool): 是否打印详细信息
        """
        super(LPIPS_vgg16_single_channel, self).__init__()
        
        if verbose:
            print('Setting up [%s] perceptual loss: trunk [%s], v[%s], spatial [%s]' %
                  ('LPIPS' if lpips else 'baseline', net, version, 'on' if spatial else 'off'))

        # 保存配置参数
        self.pnet_type = net
        self.pnet_tune = pnet_tune
        self.pnet_rand = pnet_rand
        self.spatial = spatial
        self.lpips = lpips
        self.version = version
        
        # 输入归一化层
        self.scaling_layer = ScalingLayer()

        # ===========================
        # 网络架构配置
        # ===========================
        if self.pnet_type in ['vgg', 'vgg16']:
            # VGG16各层的通道数
            self.chns = [64, 128, 256, 512, 512]
        else:
            raise NotImplementedError("目前只支持VGG16")
            
        self.L = len(self.chns)  # 层数

        # ===========================
        # 骨干网络：单通道VGG16
        # ===========================
        # 使用专门为单通道输入设计的VGG16
        self.net = vgg16_singlechannel(
            pretrained=not self.pnet_rand,    # 是否使用ImageNet预训练
            requires_grad=self.pnet_tune       # 是否允许梯度更新
        )

        # ===========================
        # 学习的线性层（LPIPS的核心）
        # ===========================
        if lpips:
            # 为每一层创建学习的线性权重
            self.lin0 = NetLinLayer(self.chns[0], use_dropout=use_dropout)  # 64通道
            self.lin1 = NetLinLayer(self.chns[1], use_dropout=use_dropout)  # 128通道
            self.lin2 = NetLinLayer(self.chns[2], use_dropout=use_dropout)  # 256通道
            self.lin3 = NetLinLayer(self.chns[3], use_dropout=use_dropout)  # 512通道
            self.lin4 = NetLinLayer(self.chns[4], use_dropout=use_dropout)  # 512通道
            
            self.lins = [self.lin0, self.lin1, self.lin2, self.lin3, self.lin4]
            self.lins = nn.ModuleList(self.lins)

            # ===========================
            # 加载预训练权重
            # ===========================
            if pretrained:
                if model_path is None:
                    # 使用默认的预训练权重路径
                    import inspect
                    import os
                    model_path = os.path.abspath(os.path.join(
                        inspect.getfile(self.__init__), '..', 
                        'pretrained_weights/lpips_weights/v%s/%s.pth' % (version, net)
                    ))

                if verbose:
                    print('Loading model from: %s' % model_path)
                
                # 加载权重，允许部分匹配（因为我们修改了输入通道）
                self.load_state_dict(torch.load(model_path, map_location='cpu'), strict=False)

        # 设置为评估模式
        if eval_mode:
            self.eval()

    def forward(self, in0, in1, retPerLayer=False):
        """
        计算LPIPS感知损失
        
        Args:
            in0 (torch.Tensor): 第一幅图像（通常是预测）
                形状: (B, H, W) 或 (B, C, H, W)
                数值范围: [0, 1]
                
            in1 (torch.Tensor): 第二幅图像（通常是目标）
                形状: (B, H, W) 或 (B, C, H, W)
                数值范围: [0, 1]
                
            retPerLayer (bool): 是否返回每层的损失
                False: 只返回总损失（常用）
                True: 返回(总损失, 各层损失列表)
                
        Returns:
            torch.Tensor: LPIPS感知损失值
            如果retPerLayer=True，则返回(总损失, 各层损失)
            
        计算流程：
        1. 输入预处理：重塑和归一化
        2. 特征提取：通过VGG16获取多层特征
        3. 特征归一化：确保特征在合理范围内
        4. 差异计算：计算特征空间距离
        5. 学习权重：通过线性层加权不同层的贡献
        6. 空间聚合：空间平均或保持空间分辨率
        """
        
        # ===========================
        # 输入预处理
        # ===========================
        # 重塑输入为4D张量：(B, 1, H, W)
        in0_input = in0.reshape(-1, 1, in0.shape[-2], in0.shape[-1])
        in1_input = in1.reshape(-1, 1, in1.shape[-2], in1.shape[-1])

        # 输入归一化（版本0.1修复了归一化bug）
        if self.version == '0.1':
            in0_input = self.scaling_layer(in0_input)
            in1_input = self.scaling_layer(in1_input)

        # ===========================
        # 多层特征提取
        # ===========================
        # 通过VGG16提取多层特征
        outs0 = self.net.forward(in0_input)  # 各层特征列表
        outs1 = self.net.forward(in1_input)  # 各层特征列表
        
        feats0, feats1, diffs = {}, {}, {}

        # ===========================
        # 逐层特征处理
        # ===========================
        for kk in range(self.L):
            # 特征归一化：确保特征在合理的数值范围内
            feats0[kk] = normalize_tensor(outs0[kk])
            feats1[kk] = normalize_tensor(outs1[kk])
            
            # 计算特征差异（平方距离）
            diff = (feats0[kk] - feats1[kk]) ** 2
            diffs[kk] = diff

        # ===========================
        # 学习权重和空间聚合
        # ===========================
        if self.lpips:
            # 使用学习的线性层加权特征差异
            if self.spatial:
                # 保持空间分辨率，上采样到输入尺寸
                res = [upsample(self.lins[kk](diffs[kk]), out_HW=in0.shape[2:]) 
                       for kk in range(self.L)]
            else:
                # 空间平均，输出标量
                res = [spatial_average(self.lins[kk](diffs[kk]), keepdim=True).mean(dim=0, keepdim=True) 
                       for kk in range(self.L)]
        else:
            # 基础模式：简单求和各层特征
            if self.spatial:
                res = [upsample(diffs[kk].sum(dim=1, keepdim=True), out_HW=in0.shape[2:]) 
                       for kk in range(self.L)]
            else:
                res = [spatial_average(diffs[kk].sum(dim=1, keepdim=True), keepdim=True).mean(dim=0, keepdim=True) 
                       for kk in range(self.L)]

        # ===========================
        # 最终损失计算
        # ===========================
        # 累加所有层的贡献
        val = 0
        for l in range(self.L):
            val += res[l]
        
        if retPerLayer:
            return (val, res)
        else:
            return val




def normalize_double_tensor(in_feat, ref_feat,eps=1e-10):
    norm_factor = torch.sqrt(torch.sum(ref_feat**2,dim=1,keepdim=True))
    return in_feat/(norm_factor+eps), ref_feat/(norm_factor+eps)

def normalize_tensor(in_feat,eps=1e-10):
    norm_factor = torch.sqrt(torch.sum(in_feat**2,dim=1,keepdim=True))
    return in_feat/(norm_factor+eps)

def spatial_average(in_tens, keepdim=True):
    return in_tens.mean([2,3],keepdim=keepdim)

def upsample(in_tens, out_HW=(64,64)): # assumes scale factor is same for H and W
    in_H, in_W = in_tens.shape[2], in_tens.shape[3]
    return nn.Upsample(size=out_HW, mode='bilinear', align_corners=False)(in_tens)

class NetLinLayer(nn.Module):
    ''' A single linear layer which does a 1x1 conv '''
    def __init__(self, chn_in, chn_out=1, use_dropout=False):
        super(NetLinLayer, self).__init__()

        layers = [nn.Dropout(),] if(use_dropout) else []
        layers += [nn.Conv2d(chn_in, chn_out, 1, stride=1, padding=0, bias=False),]
        self.model = nn.Sequential(*layers)

    def forward(self, x):
        return self.model(x)
    
class ScalingLayer(nn.Module):
    def __init__(self):
        super(ScalingLayer, self).__init__()

        # value range [-1,1]
        # self.register_buffer('shift', torch.Tensor([-.030,-.088,-.188])[None,:,None,None])
        # self.register_buffer('scale', torch.Tensor([.458,.448,.450])[None,:,None,None])

        # value range [0, 1]
        # self.register_buffer('shift', torch.Tensor([0.485, 0.456, 0.406])[None,:,None,None].mean(dim=1,keepdim=True))
        # self.register_buffer('scale', torch.Tensor([0.229, 0.224, 0.225])[None,:,None,None].mean(dim=1,keepdim=True))

        # self.register_buffer('shift', torch.Tensor([0.485, 0.456, 0.406])[None,:,None,None].mean(dim=1,keepdim=True))
        # self.register_buffer('scale', torch.Tensor([0.229, 0.224, 0.225])[None,:,None,None].mean(dim=1,keepdim=True))
        self.shift =  torch.Tensor([0.485, 0.456, 0.406]).mean(dim=0).item()
        self.scale =  torch.Tensor([0.229, 0.224, 0.225]).mean(dim=0).item()
        # normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406],
        #                                 std=[0.229, 0.224, 0.225])

    def forward(self, inp):
        return (inp - self.shift) / self.scale


class vgg16_singlechannel(torch.nn.Module):
    def __init__(self, requires_grad=False, pretrained=True, lpips=True, use_dropout=False):
        super(vgg16_singlechannel, self).__init__()
        # vgg_pretrained_features = torchvision.models.vgg16(pretrained=pretrained).features
        vgg_pretrained_features = torchvision.models.vgg16(weights=torchvision.models.VGG16_Weights.IMAGENET1K_V1).features
        # vgg_pretrained_features = torch.hub.load('pytorch/vision:v0.10.0', 'vgg16', pretrained=True).features
        self.slice1 = torch.nn.Sequential()
        self.slice2 = torch.nn.Sequential()
        self.slice3 = torch.nn.Sequential()
        self.slice4 = torch.nn.Sequential()
        self.slice5 = torch.nn.Sequential()
        self.N_slices = 5
        self.slice1.add_module(str(0), torch.nn.Conv2d(1, 64, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1) ))

        self.slice1[0].weight = nn.Parameter( vgg_pretrained_features[0].weight.sum(dim=1,keepdim=True) )
        self.slice1[0].bias = nn.Parameter( vgg_pretrained_features[0].bias )


        for x in range(1, 4):
            self.slice1.add_module(str(x), vgg_pretrained_features[x])
        for x in range(4, 9):
            self.slice2.add_module(str(x), vgg_pretrained_features[x])
        for x in range(9, 16):
            self.slice3.add_module(str(x), vgg_pretrained_features[x])
        for x in range(16, 23):
            self.slice4.add_module(str(x), vgg_pretrained_features[x])
        for x in range(23, 30):
            self.slice5.add_module(str(x), vgg_pretrained_features[x])
        if not requires_grad:
            for param in self.parameters():
                param.requires_grad = False


    def forward(self, X):
        h = self.slice1(X)
        h_relu1_2 = h
        h = self.slice2(h)
        h_relu2_2 = h
        h = self.slice3(h)
        h_relu3_3 = h
        h = self.slice4(h)
        h_relu4_3 = h
        h = self.slice5(h)
        h_relu5_3 = h
        vgg_outputs = namedtuple("VggOutputs", ['relu1_2', 'relu2_2', 'relu3_3', 'relu4_3', 'relu5_3'])
        out = vgg_outputs(h_relu1_2, h_relu2_2, h_relu3_3, h_relu4_3, h_relu5_3)

        return out






class Averager():

    def __init__(self):
        self.n = 0.0
        self.v = 0.0

    def add(self, v, n=1.0):
        if not np.isnan(v):
            self.v = (self.v * self.n + v * n) / (self.n + n)
            self.n += n

    def item(self):
        return self.v


class Timer():

    def __init__(self):
        self.v = time.time()

    def s(self):
        self.v = time.time()

    def t(self):
        return time.time() - self.v


def time_text(t):
    if t >= 3600:
        return '{:.1f}h'.format(t / 3600)
    elif t >= 60:
        return '{:.1f}m'.format(t / 60)
    else:
        return '{:.1f}s'.format(t)


_log_path = None


def set_log_path(path):
    global _log_path
    _log_path = path


def log(obj, filename='log.txt'):
    print(obj)
    if _log_path is not None:
        with open(os.path.join(_log_path, filename), 'a') as f:
            print(obj, file=f)


def ensure_path(path, remove=True):
    basename = os.path.basename(path.rstrip('/'))
    if os.path.exists(path):
        if remove and ( input('{} exists, remove? (y/[n]): '.format(path)) == 'y'):
            print('removed !')
            shutil.rmtree(path)
            os.makedirs(path)
    else:
        os.makedirs(path)


def set_save_path(save_path, remove=True):
    ensure_path(save_path, remove=remove)
    set_log_path(save_path)
    writer = SummaryWriter(os.path.join(save_path, 'tensorboard'))
    return log, writer

def compute_num_params(model, text=False):
    tot = int(sum([np.prod(p.shape) for p in model.parameters()]))
    if text:
        if tot >= 1e6:
            return '{:.1f}M'.format(tot / 1e6)
        else:
            return '{:.1f}K'.format(tot / 1e3)
    else:
        return tot


def make_optimizer(param_list, optimizer_spec, load_sd=False):
    """
    优化器工厂函数
    
    根据配置字典创建PyTorch优化器实例，与models.make()和datasets.make()保持一致的设计模式。
    支持从检查点恢复优化器状态。
    
    Args:
        param_list: 模型参数列表，通常是model.parameters()
        optimizer_spec (dict): 优化器配置字典
            格式: {
                'name': 'adam',           # 优化器类型
                'args': {                 # 优化器参数
                    'lr': 1e-4,
                    'weight_decay': 1e-5,
                    ...
                },
                'sd': state_dict         # 可选：优化器状态字典
            }
        load_sd (bool): 是否加载状态字典（用于恢复训练）
        
    Returns:
        torch.optim.Optimizer: 配置好的优化器实例
        
    支持的优化器：
    - 'sgd': 随机梯度下降
    - 'adam': Adam优化器（SeReNet默认使用）
    
    使用场景：
    1. 训练开始：make_optimizer(model.parameters(), config['optimizer'])
    2. 恢复训练：make_optimizer(params, checkpoint['optimizer'], load_sd=True)
    
    在SeReNet中的典型配置：
    ```yaml
    optimizer:
      name: adam
      args:
        lr: 1.e-4  # 学习率
    ```
    
    设计优势：
    - 统一的工厂模式：与models和datasets保持一致
    - 配置驱动：所有参数都在配置文件中
    - 状态恢复：支持断点续训
    - 易扩展：添加新优化器只需更新字典
    """
    # 优化器类型映射
    Optimizer = {
        'sgd': SGD,      # 随机梯度下降
        'adam': Adam     # Adam优化器（SeReNet推荐）
    }[optimizer_spec['name']]
    
    # 创建优化器实例
    optimizer = Optimizer(param_list, **optimizer_spec['args'])
    
    # 可选的状态恢复
    if load_sd:
        optimizer.load_state_dict(optimizer_spec['sd'])
    
    return optimizer


def make_coord(shape, ranges=None, flatten=True, device='cpu'):
    """
    生成用于grid_sample和几何变换的标准化坐标网格。
    
    Args:
        shape (list): 网格形状 [H, W] 或 [D, H, W]
        ranges (list, optional): 每个维度的坐标范围
            默认None表示所有维度使用[-1, 1]
            格式: [(min1, max1), (min2, max2), ...]
        flatten (bool): 是否将网格展平
            True: 输出形状 [N, ndim]，N=prod(shape)
            False: 输出形状 [*shape, ndim]
        device (str): 张量设备 ('cpu', 'cuda', etc.)
        
    Returns:
        torch.Tensor: 标准化坐标网格
            坐标值在网格中心点，避免边界效应
            
    坐标计算细节：
    对于尺寸n和范围[v0, v1]：
    - 网格间距: step = (v1 - v0) / n
    - 中心偏移: offset = step / 2
    - 坐标序列: v0 + offset + i * step, i = 0,1,...,n-1
    
    这确保坐标位于网格单元的中心，而不是边界上。
    
    与grid_sample的兼容性：
    - 默认范围[-1, 1]符合grid_sample的要求
    - 坐标顺序为(x, y)，匹配grid_sample约定
    - 支持任意维度的坐标生成
    """
    coord_seqs = []
    
    # 为每个维度生成坐标序列
    for i, n in enumerate(shape):
        # 确定坐标范围
        if ranges is None:
            v0, v1 = -1, 1              # 默认标准化范围
        else:
            v0, v1 = ranges[i]          # 自定义范围
        
        # 计算网格间距的一半（用于中心对齐）
        r = (v1 - v0) / (2 * n)
        
        # 生成中心对齐的坐标序列
        # v0 + r: 第一个网格中心
        # (2 * r) * torch.arange(n): 等间距分布
        seq = v0 + r + (2 * r) * torch.arange(n, device=device, dtype=torch.float32)
        coord_seqs.append(seq)
    
    # 生成多维网格
    # indexing='ij': 使用矩阵索引约定（i行j列）
    ret = torch.stack(torch.meshgrid(*coord_seqs, indexing='ij'), dim=-1)
    
    # 可选的展平操作
    if flatten:
        ret = ret.view(-1, ret.shape[-1])   # [prod(shape), ndim]
    return ret


def calc_psnr(sr, hr, dataset=None, scale=1, rgb_range=1):
    diff = (sr - hr) / rgb_range

    valid = diff
    mse = valid.pow(2).mean()
    return -10 * torch.log10(mse)
