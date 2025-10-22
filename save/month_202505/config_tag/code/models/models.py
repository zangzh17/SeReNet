"""
models.py - 模型工厂和注册系统

这个文件实现了一个灵活的模型管理系统，用于：
1. 动态注册不同的模型类
2. 根据配置文件统一创建模型实例
3. 支持参数覆盖和状态字典加载

设计模式：
- 注册器模式：通过装饰器自动注册模型类
- 工厂模式：根据名称和参数创建模型实例
- 策略模式：支持不同模型的统一接口
"""

import copy

# ===========================
# 全局模型注册表
# ===========================
# 字典存储所有已注册的模型类
# 格式：{'model_name': ModelClass, ...}
# 例如：{'serenet': SeReNetModel, 'unet': UNetModel, ...}
models = {}


def register(name):
    """
    模型注册装饰器
    
    这是一个装饰器工厂，用于将模型类注册到全局models字典中。
    使用方法：
        @register('serenet')
        class SeReNet(nn.Module):
            ...
    
    Args:
        name (str): 模型的注册名称，将用于配置文件中的model.name字段
    
    Returns:
        decorator: 实际的装饰器函数
        
    工作流程：
        1. register('serenet') 返回装饰器函数
        2. 装饰器接收模型类作为参数
        3. 将 models['serenet'] = ModelClass
        4. 返回原始类（不修改类本身）
    
    优势：
        - 自动化注册：无需手动维护模型列表
        - 解耦设计：模型定义和注册分离
        - 扩展性好：添加新模型只需加装饰器
    """
    def decorator(cls):
        """
        实际的装饰器函数
        
        Args:
            cls: 要注册的模型类
            
        Returns:
            cls: 返回原始类（装饰器不修改类）
        """
        models[name] = cls
        return cls
    return decorator


def make(model_spec, args=None, load_sd=False):
    """
    模型工厂函数 - 根据配置创建模型实例
    
    这是整个模型系统的核心函数，负责：
    1. 解析模型配置
    2. 合并参数
    3. 实例化模型
    4. 可选地加载预训练权重
    
    Args:
        model_spec (dict): 模型规格字典，通常来自配置文件
            格式：{
                'name': 'serenet',           # 模型名称
                'args': {                    # 模型参数
                    'inChannels': 49,
                    'reset_param': True,
                    ...
                },
                'sd': state_dict            # 可选：预训练权重
            }
            
        args (dict, optional): 额外的参数字典，用于覆盖model_spec['args']
            用途：
            - 运行时参数调整
            - 实验参数扫描
            - 动态配置修改
            
        load_sd (bool): 是否加载状态字典（预训练权重）
            True: 从model_spec['sd']加载权重
            False: 使用随机初始化权重
            
    Returns:
        torch.nn.Module: 实例化后的模型对象
        
    使用场景：
        1. 训练开始：make(config['model'])
        2. 恢复训练：make(checkpoint['model'], load_sd=True)
        3. 参数扫描：make(config['model'], args={'lr': 0.001})
        
    异常处理：
        - 如果model_spec['name']不在models中，会抛出KeyError
        - 如果参数不匹配，模型构造函数会抛出相应异常
    """
    
    # ===========================
    # 参数处理和合并
    # ===========================
    if args is not None:
        # 深拷贝原始参数，避免修改配置文件中的原始数据
        # 这很重要，因为配置可能被多次使用
        model_args = copy.deepcopy(model_spec['args'])
        
        # 用额外参数更新模型参数
        # update()方法会覆盖同名键，添加新键
        model_args.update(args)
        
        # 示例：
        # model_spec['args'] = {'inChannels': 49, 'bias': True}
        # args = {'bias': False, 'dropout': 0.1}
        # 结果：{'inChannels': 49, 'bias': False, 'dropout': 0.1}
    else:
        # 如果没有额外参数，直接使用配置文件中的参数
        model_args = model_spec['args']
    
    # ===========================
    # 模型实例化
    # ===========================
    # 从注册表中获取模型类
    model_class = models[model_spec['name']]
    
    # 使用参数实例化模型
    # **model_args 将字典解包为关键字参数
    # 等价于：model_class(inChannels=49, reset_param=True, ...)
    model = model_class(**model_args)
    
    # ===========================
    # 可选的权重加载
    # ===========================
    if load_sd:
        # 加载预训练权重或检查点权重
        # model_spec['sd'] 通常来自 torch.save() 保存的状态字典
        model.load_state_dict(model_spec['sd'])
        
        # 注意：load_state_dict() 要求：
        # 1. 键名完全匹配
        # 2. 张量形状完全匹配
        # 3. 如果有不匹配，会抛出异常
    
    return model


# ===========================
# 使用示例和说明
# ===========================
"""
典型的使用流程：

1. 模型定义文件 (例如：serenet.py)：
   ```python
   from models import register
   import torch.nn as nn
   
   @register('serenet')
   class SeReNet(nn.Module):
       def __init__(self, inChannels, reset_param=True, **kwargs):
           super().__init__()
           # 模型定义...
   ```

2. 配置文件 (config.yaml)：
   ```yaml
   model:
     name: serenet
     args:
       inChannels: 49
       reset_param: True
   ```

3. 训练脚本：
   ```python
   import models
   
   # 从配置创建模型
   model = models.make(config['model'])
   
   # 从检查点恢复
   checkpoint = torch.load('checkpoint.pth')
   model = models.make(checkpoint['model'], load_sd=True)
   
   # 参数覆盖
   model = models.make(config['model'], args={'dropout': 0.2})
   ```

4. 模型保存：
   ```python
   # 保存时包含完整的模型规格和权重
   model_spec = config['model'].copy()
   model_spec['sd'] = model.state_dict()
   
   torch.save({
       'model': model_spec,
       'optimizer': optimizer_spec,
       'epoch': epoch
   }, 'checkpoint.pth')
   ```

优势分析：
1. **配置驱动**：模型创建完全由配置文件控制
2. **动态注册**：运行时自动发现和注册模型
3. **参数灵活**：支持配置覆盖和动态调整
4. **状态管理**：统一的权重加载和保存机制
5. **扩展性强**：添加新模型无需修改核心代码

在SeReNet项目中的作用：
- 支持不同的网络架构实验
- 简化模型配置和管理
- 支持断点续训和模型部署
- 便于超参数搜索和消融实验
"""