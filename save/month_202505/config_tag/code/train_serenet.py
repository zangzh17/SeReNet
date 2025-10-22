# SeReNet train script - 详细注释版
# 基于以下论文的方法创建:
#       Zhi Lu#, Manchang Jin#, et al.,
#       Physics-driven self-supervised learning for fast high-resolution robust 3D reconstruction of light-field microscopy
#       Nature, Methods 2025
# 联系人: ZHI LU (luzhi@tsinghua.edu.cn)
# 日期: 7/7/2024

import argparse
import os,sys
import yaml
import torch
import torch.nn as nn
from tqdm import tqdm
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
import h5py
import datasets
import models
import utils
import torch.nn.functional as F
import numpy as np
import tifffile

def make_data_loader(spec, tag=''):
    """
    创建数据加载器
    
    Args:
        spec: 数据集配置字典，包含dataset和wrapper配置
        tag: 标签，用于区分训练集('train')和验证集('val')
    
    Returns:
        DataLoader对象
    """
    if spec is None:
        return None

    # 创建基础数据集
    dataset = datasets.make(spec['dataset'])
    
    # 使用包装器包装数据集，添加PSF偏移和配置信息
    # psfshift: PSF(点扩散函数)的偏移量
    # config: 全局配置
    dataset = datasets.make(spec['wrapper'], args={'dataset': dataset,'psfshift':psfshift,'config':config})

    # 打印数据集信息
    log('{} dataset: size={}'.format(tag, len(dataset)))
    for k, v in dataset[0].items():
        log('  {}: shape={}'.format(k, tuple(v.shape)))

    # 创建数据加载器
    # 训练时shuffle=True，验证时为False
    # 训练时使用更多worker以提高数据加载速度
    loader = DataLoader(dataset, batch_size=spec['batch_size'],
        shuffle=(tag == 'train'), 
        num_workers=1+5*int(tag == 'train'), 
        pin_memory=True, 
        persistent_workers=True)
    return loader


def make_data_loaders():
    """
    创建训练和验证数据加载器
    
    Returns:
        tuple: (train_loader, val_loader)
    """
    train_loader = make_data_loader(config.get('train_dataset'), tag='train')
    val_loader = make_data_loader(config.get('val_dataset'), tag='val')
    return train_loader, val_loader


def prepare_training():
    """
    准备训练所需的模型、优化器和学习率调度器
    支持从检查点恢复训练
    
    Returns:
        tuple: (model, optimizer, epoch_start, lr_scheduler)
    """
    if config.get('resume') is not None:
        # 从检查点恢复训练
        sv_file = torch.load(config['resume'])
        model = models.make(sv_file['model'], load_sd=True).cuda()
        optimizer = utils.make_optimizer(
            model.parameters(), sv_file['optimizer'], load_sd=True)
        epoch_start = sv_file['epoch'] + 1
        
        # 设置学习率调度器
        if config.get('multi_step_lr') is None:
            lr_scheduler = None
        else:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])
            # 恢复调度器状态到正确的epoch
            for _ in range(epoch_start - 1):
                lr_scheduler.step()
    else:
        # 从头开始训练
        model = models.make(config['model']).cuda()
        optimizer = utils.make_optimizer(
            model.parameters(), config['optimizer'])
        epoch_start = 1
        
        if config.get('multi_step_lr') is None:
            lr_scheduler = None
        else:
            lr_scheduler = MultiStepLR(optimizer, **config['multi_step_lr'])

    # 打印模型信息
    log('model: #params={}'.format(utils.compute_num_params(model, text=True)))
    log('model details: ')
    log(model)
    return model, optimizer, epoch_start, lr_scheduler


def eval_tensorboard(loader, model, psfshift=None, global_psf=None, 
              verbose=False, writer=None, config=None, EPOCH=0, save_path=None, 
              tensorboard_image_writing=True, IDX=0):
    """
    验证函数，计算PSNR并将结果写入TensorBoard
    
    Args:
        loader: 验证数据加载器
        model: 训练的模型
        psfshift: PSF偏移量
        global_psf: 全局PSF
        verbose: 是否显示详细信息
        writer: TensorBoard写入器
        config: 配置字典
        EPOCH: 当前epoch
        save_path: 保存路径
        tensorboard_image_writing: 是否写入图像到TensorBoard
        IDX: 图像索引
    
    Returns:
        float: 平均PSNR值
    """
    model.eval()  # 设置为评估模式
    
    # 获取采样视图数量
    num_sample_views = config.get('val_dataset')['wrapper']['args']['sample_views']
    
    # 创建视图选择权重，所有视图权重相等
    selection_weight = torch.ones(1, len(input_views)) * 1.0
    
    # 如果配置了中心视图采样，将第一个视图权重设为0
    if config.get('val_dataset')['wrapper']['args']['sample_centerview'] is not None:
        selection_weight[0, 0] = 0

    # 使用PSNR作为评估指标
    metric_fn = utils.calc_psnr
    val_res = utils.Averager()  # 用于计算平均PSNR

    pbar = tqdm(loader, leave=False, desc='val', ncols=0)
    
    for batch in pbar:
        # 将数据移到GPU
        for k, v in batch.items():
            batch[k] = v.cuda()
            
        with torch.no_grad():
            # 模型前向传播
            # Nnum: 光场显微镜的视图总数
            # scanning: 扫描参数
            pred = model(batch['inp'], Nnum / scanning)

        # 处理数值异常
        pred[torch.isnan(pred)] = 0
        pred[torch.isinf(pred)] = 0

        # 选择要评估的视图
        if config.get('val_dataset')['wrapper']['args']['sample_centerview'] is not None:
            # 如果有中心视图，保留第一个视图并随机选择其他视图
            selected_index = torch.cat([torch.tensor([0]),
                torch.multinomial(selection_weight.view(-1), num_sample_views - 1, 
                                replacement=False, out=None)], dim=0)
        else:
            # 随机选择视图
            selected_index = torch.multinomial(selection_weight.view(-1), 
                                             num_sample_views, replacement=False, out=None)

        # 获取对应的输入光场数据
        input_lf = batch['lf'][:, selected_index, :, :]

        if config.get('bpmode') == 'selectiviews':
            # 前向投影：将3D重建结果投影回光场图像
            # 选择对应的PSF
            psf = global_psf[selected_index, :, :, :].unsqueeze(0).cuda()
            predLF = torch.zeros(psf.shape[0:2] + pred.shape[3:], device='cuda:0')
            
            # 逐层进行光场成像仿真
            for blk in range(psf.shape[-3]):
                predLF = predLF + utils.imagingLFM(pred[:, :, blk*(1):(blk+1)*(1), :, :], 
                    psf[:, :, blk*(1):(blk+1)*(1), :, :])
        else:
            raise NotImplementedError

        # 如果预测和输入尺寸不匹配，进行插值调整
        if predLF.shape != input_lf.shape:
            predLF = torch.nn.functional.interpolate(predLF, size=input_lf.shape[2:], 
                                                   mode='bicubic', align_corners=False)

        # 归一化处理
        input_lf = utils.normalize_percentile(input_lf.cpu(), low=0., high=100).clamp(0, 1)
        predLF = utils.normalize_percentile(predLF.cpu(), low=5., high=100).clamp(0, 1)
        
        # 计算PSNR
        res = metric_fn(predLF, input_lf)
        val_res.add(res.item(), batch['inp'].shape[0])

        # 如果有合成体积数据，进行处理
        if 'volume' in batch.keys():
            synthetic_volume = batch['volume'][0:1, 5:-5, 30:-30, 30:-30]
            synthetic_volume = utils.normalize_percentile(synthetic_volume.cpu(), 
                                                        low=10., high=100).clamp(0, 1)

        # TensorBoard图像记录
        if 'writer' in locals().keys() and tensorboard_image_writing == True:
            tensorboard_image_writing = False
            
            # 每10个epoch保存一次TIFF文件
            if (EPOCH % 10 == 0) and save_path is not None:
                tifffile.imwrite(os.path.join(save_path, 'epoch{:03d}.tiff'.format(EPOCH)), 
                               np.float32(pred[0, 0, :, :, :].squeeze().cpu()), 
                               imagej=True, metadata={'axes': 'ZYX'}, compression='zlib')

            # 准备3D体积的XY、XZ、YZ最大投影
            pred = pred[0:1, 0:1, 5:-5, 30:-30, 30:-30]
            pred = utils.normalize_percentile(pred.cpu(), low=10., high=100).clamp(0, 1)
            
            # 创建三视图：XY平面最大投影、XZ平面最大投影、YZ平面最大投影
            predxyxzyz = torch.cat([
                torch.cat([pred[0, 0, :, :, :].max(0).values,  # XY投影
                          pred[0, 0, :, :, :].max(2).values.permute(1, 0)], dim=1),  # XZ投影
                F.pad(pred[0, 0, :, :, :].max(1).values, (0, pred.shape[2]))], dim=0).cpu()  # YZ投影

            # 写入TensorBoard
            writer.add_image('val_pred', utils.cmap[(predxyxzyz * 255).long()].cpu(), 
                           dataformats='HWC', global_step=EPOCH)
            writer.add_image('val_predLF', utils.cmap[(predLF[0, 0, :, :] * 255).long()].cpu(), 
                           dataformats='HWC', global_step=EPOCH)
            writer.add_image('val_inputLF', utils.cmap[(input_lf[0, 0, :, :] * 255).long()].cpu(), 
                           dataformats='HWC', global_step=EPOCH)

            # 如果有合成体积，也记录其三视图
            if 'synthetic_volume' in locals().keys():
                synthetic_volume_xyxzyz = torch.cat([
                    torch.cat([synthetic_volume[0, :, :, :].max(0).values,
                              synthetic_volume[0, :, :, :].max(2).values.permute(1, 0)], dim=1),
                    F.pad(synthetic_volume[0, :, :, :].max(1).values, 
                          (0, synthetic_volume.shape[-3]))], dim=0).cpu()
                writer.add_image('val_syntheticVolume', 
                               utils.cmap[(synthetic_volume_xyxzyz * 255).long()].cpu(), 
                               dataformats='HWC', global_step=EPOCH)

        if verbose:
            pbar.set_description('val {:.4f}'.format(val_res.item()))

    return val_res.item()

def train(train_loader, model, optimizer):
    """
    训练函数，执行一个epoch的训练
    
    Args:
        train_loader: 训练数据加载器
        model: 要训练的模型
        optimizer: 优化器
    
    Returns:
        float: 平均训练损失
    """
    model.train()  # 设置为训练模式
    train_loss = utils.Averager()  # 用于计算平均损失

    for batch in tqdm(train_loader, leave=False, desc='train', ncols=0):
        # 将数据移到GPU
        for k, v in batch.items():
            batch[k] = v.cuda(non_blocking=True)

        # 数据增强：随机缩放和背景噪声
        rand_factor = 1.  # 随机缩放因子（当前固定为1）
        rand_bg = torch.rand(1).item() * 0.  # 随机背景噪声（当前为0）
        
        # 对输入数据应用增强
        batch['inp'] = batch['inp'] * rand_factor + rand_bg * global_psf_sumdhw.reshape(1, -1, 1, 1, 1)
        batch['lf'] = batch['lf'] * rand_factor + rand_bg * global_psf_sumdhw.reshape(1, -1, 1, 1)
        
        # 模型前向传播
        # pred: 上采样后的3D重建结果
        # pred_woupsample: 未上采样的3D重建结果
        pred, pred_woupsample = model(batch['inp'], Nnum / scanning)

        # 选择训练用的视图
        if config.get('train_dataset')['wrapper']['args']['sample_centerview'] is not None:
            selected_index = torch.cat([torch.tensor([0]),
                torch.multinomial(selection_weight.view(-1), num_sample_views - 1, 
                                replacement=False, out=None)], dim=0)
        else:
            selected_index = torch.multinomial(selection_weight.view(-1), 
                                             num_sample_views, replacement=False, out=None)

        if config.get('bpmode') == 'selectiviews':
            # 前向投影：将3D重建结果投影为光场图像
            psf = global_psf[selected_index, :, :, :].unsqueeze(0).cuda()
            predLF = torch.zeros(psf.shape[0:2] + pred.shape[3:], device='cuda:0')
            
            # 逐层进行光场成像仿真
            for blk in range(psf.shape[-3]):
                predLF = predLF + utils.imagingLFM(pred[:, :, blk*(1):(blk+1)*(1), :, :], 
                    psf[:, :, blk*(1):(blk+1)*(1), :, :])
        else:
            pass

        # 获取对应的真实光场数据
        input_lf = batch['lf'][:, selected_index, :, :]
        
        # 尺寸匹配
        if predLF.shape != input_lf.shape:
            predLF = torch.nn.functional.interpolate(predLF, size=input_lf.shape[2:], 
                                                   mode='bilinear', align_corners=False)

        # 计算损失
        B, A, H, W = input_lf.shape
        
        # 计算每个样本每个视图的最大值，用于归一化
        # 使用99.9%分位数作为最大值，避免异常值影响
        input_lf_maxval = torch.quantile(input_lf.reshape(B, A, -1), 0.999, dim=2).reshape(B, A, 1, 1).abs() + 1
        
        # 主要损失：像素级L1损失，归一化后计算
        loss = loss_fns['pixel_loss1'](predLF, input_lf) / input_lf_maxval.mean()

        # 可选的感知损失
        if ('perceptual_loss') in loss_fns.keys():
            loss = loss + loss_fns['perceptual_loss'](predLF / input_lf_maxval, input_lf / input_lf_maxval)

        # 正则化项：确保预测值为正（物理约束）
        if True:
            loss = loss + 1000 * torch.nn.L1Loss()(pred_woupsample, pred_woupsample.abs())

        train_loss.add(loss.item())

        # 反向传播和优化
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # 清理内存
        pred = None; loss = None; predLF = None; psf = None; selected_index = None

    return train_loss.item()


def main(config_, save_path):
    """
    主训练函数
    
    Args:
        config_: 配置字典
        save_path: 模型和日志保存路径
    
    Returns:
        float: 最终训练损失
    """
    global config, epoch, Nnum, scanning, shift, selection_weight, num_sample_views, loss_fns

    config = config_

    # 创建数据加载器
    train_loader, val_loader = make_data_loaders()

    # 准备训练组件
    model, optimizer, epoch_start, lr_scheduler = prepare_training()

    # 多GPU支持
    n_gpus = len(os.environ['CUDA_VISIBLE_DEVICES'].split(','))
    if n_gpus > 1:
        model = nn.parallel.DataParallel(model)

    # 设置损失函数
    loss_fns = {}
    for key in config.get('loss_fns'):
        loss_fns[key] = eval(config.get('loss_fns')[key])

    # 训练参数
    epoch_max = config['epoch_max']  # 最大训练轮数
    epoch_val = config.get('epoch_val')  # 验证间隔
    epoch_save = config.get('epoch_save')  # 保存间隔
    
    # 光场显微镜参数
    Nnum = config.get('train_dataset')['wrapper']['args']['Nnum']  # 视图总数
    scanning = config.get('train_dataset')['wrapper']['args']['scanning']  # 扫描参数

    # 计算PSF偏移
    shift = (psfshift / Nnum * scanning).cuda()

    # 视图采样参数
    num_sample_views = config.get('train_dataset')['wrapper']['args']['sample_views']
    selection_weight = torch.ones(1, len(input_views)) * 1.0

    # 中心视图处理
    if config.get('train_dataset')['wrapper']['args']['sample_centerview'] is not None:
        selection_weight[0, 0] = 0

    max_val_v = -1e18  # 记录最佳验证性能
    timer = utils.Timer()

    # 主训练循环
    for epoch in range(epoch_start, epoch_max + 1):
        t_epoch_start = timer.t()
        log_info = ['epoch {}/{}'.format(epoch, epoch_max)]

        # 记录学习率
        writer.add_scalar('lr', optimizer.param_groups[0]['lr'], epoch)

        # 训练一个epoch
        train_loss = train(train_loader, model, optimizer)

        # 更新学习率
        if lr_scheduler is not None:
            lr_scheduler.step()

        log_info.append('train: loss={:.4f}'.format(train_loss))
        writer.add_scalars('loss', {'train': train_loss}, epoch)

        # 保存模型状态
        model_spec = config['model']
        model_spec['sd'] = model.state_dict()
        optimizer_spec = config['optimizer']
        optimizer_spec['sd'] = optimizer.state_dict()
        sv_file = {
            'model': model_spec,
            'optimizer': optimizer_spec,
            'epoch': epoch
        }

        # 保存最新模型
        torch.save(sv_file, os.path.join(save_path, 'epoch-last.pth'))

        # 定期保存检查点
        if (epoch_save is not None) and (epoch % epoch_save == 0):
            torch.save(sv_file, os.path.join(save_path, 'epoch-{}.pth'.format(epoch)))

        # 验证
        if (epoch_val is not None) and (epoch % epoch_val == 0):
            val_res = eval_tensorboard(val_loader, model,
                psfshift=psfshift,
                global_psf=global_psf,
                writer=writer,
                config=config,
                EPOCH=epoch,
                save_path=save_path)

            log_info.append('val: psnr={:.4f}'.format(val_res))
            writer.add_scalars('psnr', {'val': val_res}, epoch)
            
            # 保存最佳模型
            if val_res > max_val_v:
                max_val_v = val_res
                torch.save(sv_file, os.path.join(save_path, 'epoch-best.pth'))

        # 时间统计和日志
        t = timer.t()
        prog = (epoch - epoch_start + 1) / (epoch_max - epoch_start + 1)
        t_epoch = utils.time_text(t - t_epoch_start)
        t_elapsed, t_all = utils.time_text(t), utils.time_text(t / prog)
        log_info.append('{} {}/{}'.format(t_epoch, t_elapsed, t_all))

        log(', '.join(log_info))
        writer.flush()

    return train_loss
        

if __name__ == '__main__':
    # 命令行参数解析
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', default='./configs/train-serenet/serenet_Nnum13_bubtub.yaml')
    parser.add_argument('--name', default='202505/')
    parser.add_argument('--tag', default=None)
    parser.add_argument('--gpu', default='0')
    args = parser.parse_args()

    # 设置GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu

    # 加载配置文件
    with open(args.config, 'r') as f:
        config = yaml.load(f, Loader=yaml.FullLoader)
        print('config loaded.')

    # 设置保存路径
    save_name = args.name
    save_name += '/' + args.config.split('/')[-1][:-len('.yaml')]
    if args.tag is not None:
        save_name += '_' + args.tag
    save_path = os.path.join('../../../../save', save_name)
    
    # 全局变量声明
    global global_psf, psfshift, input_views, log, writer, global_psf_sumdhw, global_psf_sumhw
    
    # 获取输入视图索引
    input_views = torch.tensor(config.get('input_views'))
    
    # 设置日志和TensorBoard
    log, writer = utils.set_save_path(save_path)

    # 保存配置文件
    with open(os.path.join(save_path, 'config.yaml'), 'w') as f:
        yaml.dump(config, f, sort_keys=False)

    # 备份代码
    os.system(f'cp -r ../code {save_path}')
    log('current workdir is ' + os.getcwd())
    log(f'back up successfully in {save_path}')
    command = 'python ' + ' '.join(sys.argv)
    log('running command: ')
    log(command)

    # 加载PSF数据
    if config.get('debug_mode') is not None:
        # 调试模式：使用虚拟PSF
        global_psf = torch.ones(len(input_views), 101, 195, 195)
    else:
        # 正常模式：从文件加载PSF
        if config.get('psf').endswith('.mat'):
            # 从MATLAB文件加载
            f = h5py.File(config.get('psf'), 'r')
            global_psf = f.get('psf')
            global_psf = np.array(global_psf)
            global_psf = torch.tensor(global_psf, dtype=torch.float32)
        elif config.get('psf').endswith('.pt'):
            # 从PyTorch文件加载
            global_psf = torch.load(config.get('psf'))
        else:
            raise NotImplementedError
        
        # PSF维度转换
        if len(global_psf.shape) == 5:  
            # MATLAB格式: H,W,U,V,D → PyTorch格式: A,D,H,W
            global_psf = global_psf.permute(2, 1, 0, 4, 3).reshape(
                global_psf.shape[1] * global_psf.shape[2], 
                global_psf.shape[0], 
                global_psf.shape[4], 
                global_psf.shape[3]).contiguous()
            global_psf = global_psf[input_views, :, :, :]
        elif len(global_psf.shape) == 4:
            # 已经是正确格式，只需调整维度顺序
            global_psf = global_psf.permute(0, 1, 3, 2)  # H,W,D,C → C,D,H,W
        else:
            raise NotImplementedError

        # 确保PSF值非负
        global_psf[global_psf < 0] = 0

    log(f'psf loaded, psf.shape = {global_psf.shape}')

    # 加载PSF信息
    if config.get('psfinfo') is not None:
        # 使用预计算的PSF信息
        psfinfo = torch.load(config.get('psfinfo')) 
        psfshift = psfinfo['psfshift']
        log(f'using pre-computed psfinfo ' + config.get('psfinfo'))
    else:
        # 计算PSF的质心作为偏移
        psfshift = utils.get_centerofmass(global_psf)
        log(f'using psfshift center-of-mass of ' + config.get('psf'))

    # 计算PSF总和（用于归一化）
    global_psf_sumdhw = global_psf.sum((1, 2, 3), keepdim=False).cuda()

    # 开始训练
    train_loss = main(config, save_path)