"""
datasets.py - 数据集工厂和注册系统

这个文件实现了与models.py完全相同的设计模式，用于数据集管理：
1. 动态注册不同的数据集类
2. 根据配置文件统一创建数据集实例
3. 支持参数覆盖和动态配置

设计一致性的好处：
- 统一的接口风格，降低学习成本
- 模块化设计，便于扩展和维护
- 配置驱动，提高实验的可重现性

在SeReNet项目中的作用：
- 管理光场显微镜数据的加载和预处理
- 支持不同的数据格式和存储方式
- 提供统一的数据接口给训练和验证流程
"""

import copy

# ===========================
# 全局数据集注册表
# ===========================
# 字典存储所有已注册的数据集类
# 格式：{'dataset_name': DatasetClass, ...}
# 例如：{
#     'image-folder': ImageFolderDataset,
#     'paired-image-folders': PairedImageFolderDataset,
#     'hdf5-dataset': HDF5Dataset,
#     ...
# }
datasets = {}


def register(name):
    """
    数据集注册装饰器
    
    这是一个装饰器工厂，功能与models.py中的register完全相同，
    用于将数据集类注册到全局datasets字典中。
    
    使用方法：
        @register('image-folder')
        class ImageFolderDataset(torch.utils.data.Dataset):
            def __init__(self, root_path, ...):
                ...
            
            def __getitem__(self, idx):
                ...
                
            def __len__(self):
                ...
    
    Args:
        name (str): 数据集的注册名称，对应配置文件中的dataset.name字段
    
    Returns:
        decorator: 实际的装饰器函数
        
    设计目的：
        1. 自动化注册：避免手动维护数据集列表
        2. 模块解耦：数据集定义和使用分离
        3. 配置驱动：通过名称字符串创建实例
        4. 扩展友好：添加新数据集只需加装饰器
    
    在SeReNet中的应用：
        - 'image-folder': 处理光场图像文件夹
        - 'sere-wrapper': 数据预处理包装器
        - 其他可能的数据集类型...
    """
    def decorator(cls):
        """
        实际的装饰器函数
        
        Args:
            cls: 要注册的数据集类，必须继承torch.utils.data.Dataset
            
        Returns:
            cls: 返回原始类（装饰器不修改类本身）
        """
        datasets[name] = cls
        return cls
    return decorator


def make(dataset_spec, args=None):
    """
    数据集工厂函数 - 根据配置创建数据集实例
    
    这个函数与models.make()完全类似，负责：
    1. 解析数据集配置
    2. 合并参数
    3. 实例化数据集
    4. 返回可用的数据集对象
    
    Args:
        dataset_spec (dict): 数据集规格字典，来自配置文件
            格式：{
                'name': 'image-folder',        # 数据集类型
                'args': {                      # 数据集参数
                    'root_path_1': '...',
                    'repeat': 6,
                    'first_k': 15,
                    'cache': 'in_memory',
                    ...
                }
            }
            
        args (dict, optional): 额外的参数字典，用于覆盖dataset_spec['args']
            使用场景：
            - 运行时参数调整（如批次大小）
            - 数据增强参数扫描
            - 调试模式下的参数覆盖
            - A/B测试不同的数据处理策略
            
    Returns:
        torch.utils.data.Dataset: 实例化后的数据集对象
        
    配置文件映射：
        config.yaml中的：
        ```yaml
        train_dataset:
          dataset:
            name: image-folder
            args:
              root_path_1: ../../../../trainingset/bubtub_Nnum13/x3_synthetic/
              repeat: 6
              first_k: 15
        ```
        
        对应的调用：
        ```python
        dataset = make(config['train_dataset']['dataset'])
        ```
        
    异常处理：
        - 如果dataset_spec['name']不在datasets中，抛出KeyError
        - 如果参数与数据集构造函数不匹配，抛出TypeError
        - 数据路径不存在等问题会在数据集初始化时抛出相应异常
    """
    
    # ===========================
    # 参数处理和合并
    # ===========================
    if args is not None:
        # 深拷贝原始参数，防止意外修改配置文件中的数据
        # 这在多次创建数据集或参数扫描时非常重要
        dataset_args = copy.deepcopy(dataset_spec['args'])
        
        # 用额外参数更新数据集参数
        # 后传入的参数会覆盖配置文件中的同名参数
        dataset_args.update(args)
        
        # 使用示例：
        # 配置文件: {'batch_size': 1, 'shuffle': True}
        # 运行时覆盖: {'batch_size': 4, 'num_workers': 8}
        # 最终参数: {'batch_size': 4, 'shuffle': True, 'num_workers': 8}
    else:
        # 没有额外参数时，直接使用配置文件中的参数
        dataset_args = dataset_spec['args']
    
    # ===========================
    # 数据集实例化
    # ===========================
    # 从注册表中获取数据集类
    dataset_class = datasets[dataset_spec['name']]
    
    # 使用参数实例化数据集
    # **dataset_args 将字典解包为关键字参数
    # 等价于：dataset_class(root_path_1='...', repeat=6, ...)
    dataset = dataset_class(**dataset_args)
    
    return dataset


# ===========================
# 在SeReNet训练流程中的使用示例
# ===========================
"""
典型的使用流程：

1. 数据集定义文件 (例如：image_folder.py)：
   ```python
   from datasets import register
   import torch.utils.data as data
   
   @register('image-folder')
   class ImageFolderDataset(data.Dataset):
       def __init__(self, root_path_1, repeat=1, first_k=None, **kwargs):
           # 光场数据加载逻辑
           self.load_light_field_data(root_path_1, repeat, first_k)
           
       def __getitem__(self, idx):
           # 返回单个光场样本
           return {'lf': light_field, 'volume': volume, ...}
           
       def __len__(self):
           return len(self.data_list)
   ```

2. 包装器定义文件 (例如：sere_wrapper.py)：
   ```python
   @register('sere-wrapper')
   class SeReWrapper(data.Dataset):
       def __init__(self, dataset, psfshift, config, **kwargs):
           self.dataset = dataset
           self.psfshift = psfshift
           # PSF相关的预处理参数
           
       def __getitem__(self, idx):
           data = self.dataset[idx]
           # 应用PSF变换、数据增强等
           return self.preprocess(data)
   ```

3. 训练脚本中的使用 (train.py)：
   ```python
   # 创建基础数据集
   base_dataset = datasets.make(config['train_dataset']['dataset'])
   
   # 创建包装后的数据集
   wrapped_dataset = datasets.make(
       config['train_dataset']['wrapper'], 
       args={
           'dataset': base_dataset,
           'psfshift': psfshift,
           'config': config
       }
   )
   
   # 创建数据加载器
   train_loader = DataLoader(
       wrapped_dataset,
       batch_size=config['train_dataset']['batch_size'],
       shuffle=True
   )
   ```

4. 数据流水线：
   ```
   原始光场文件 
   ↓ (ImageFolderDataset)
   基础数据集 
   ↓ (SeReWrapper + PSF信息)
   预处理后的训练数据
   ↓ (DataLoader)
   批次化的训练样本
   ```

设计优势分析：

1. **统一接口**：
   - 所有数据集都通过相同的make()函数创建
   - 配置文件驱动，易于管理和重现

2. **模块化设计**：
   - 基础数据集 + 包装器的两层架构
   - 每个组件职责单一，易于测试和维护

3. **灵活扩展**：
   - 添加新数据格式只需实现新的数据集类
   - 添加新的预处理方式只需实现新的包装器

4. **参数管理**：
   - 支持配置文件和代码中的参数覆盖
   - 便于超参数搜索和实验管理

5. **可重现性**：
   - 所有数据处理参数都在配置文件中
   - 便于实验复现和结果对比

在光场显微镜项目中的特殊考虑：

1. **数据复杂性**：
   - 光场数据是4D（角度+空间）
   - 需要特殊的预处理和增强策略

2. **内存管理**：
   - 光场数据占用内存大
   - 支持不同的缓存策略（in_memory, on_disk等）

3. **物理约束**：
   - 数据增强必须符合光学原理
   - PSF信息需要正确关联

4. **多尺度处理**：
   - 支持不同分辨率的训练和测试
   - 灵活的采样和裁剪策略
"""