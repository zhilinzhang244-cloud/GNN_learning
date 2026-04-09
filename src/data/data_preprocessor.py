import os
import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data, Dataset
from sklearn.preprocessing import StandardScaler
from typing import Tuple, Optional

class VirtualCellDataset(Dataset):
    """
    虚拟细胞数据集类
    用于生成和处理虚拟细胞数据，模拟蛋白质-蛋白质相互作用网络
    """
    def __init__(self, root: str, transform=None, pre_transform=None, pre_filter=None):
        """
        初始化数据集
        
        参数:
        - root: 数据根目录
        - transform: 数据转换函数
        - pre_transform: 数据预处理函数
        - pre_filter: 数据过滤函数
        """
        super().__init__(root, transform, pre_transform, pre_filter)
    
    @property
    def raw_file_names(self):
        """原始文件名"""
        return ['nodes.csv', 'edges.csv']
    
    @property
    def processed_file_names(self):
        """处理后的文件名"""
        return ['data.pt']
    
    def download(self):
        """下载数据（此处为生成虚拟数据）"""
        self._generate_virtual_cell_data()
    
    def process(self):
        """处理数据"""
        # 加载原始数据
        nodes_path = os.path.join(self.raw_dir, 'nodes.csv')
        edges_path = os.path.join(self.raw_dir, 'edges.csv')
        
        if not os.path.exists(nodes_path) or not os.path.exists(edges_path):
            raise FileNotFoundError(f"原始数据文件不存在: {nodes_path} 或 {edges_path}")
        
        nodes_df = pd.read_csv(nodes_path)
        edges_df = pd.read_csv(edges_path)
        
        # 验证数据格式
        self._validate_data_format(nodes_df, edges_df)
        
        # 处理节点特征
        node_features = self._process_node_features(nodes_df)
        
        # 处理边
        edge_index = self._process_edges(edges_df, nodes_df)
        
        # 处理标签
        labels = self._process_labels(nodes_df)
        
        # 创建PyG数据对象
        data = Data(
            x=torch.tensor(node_features, dtype=torch.float),
            edge_index=torch.tensor(edge_index, dtype=torch.long),
            y=torch.tensor(labels, dtype=torch.long)
        )
        
        # 应用预变换
        if self.pre_transform is not None:
            data = self.pre_transform(data)
        
        # 保存处理后的数据
        os.makedirs(self.processed_dir, exist_ok=True)
        torch.save(data, os.path.join(self.processed_dir, 'data.pt'))
    
    def _validate_data_format(self, nodes_df: pd.DataFrame, edges_df: pd.DataFrame):
        """验证数据格式"""
        required_node_columns = ['node_id', 'expression_level', 'molecular_weight', 
                               'isoelectric_point', 'subcellular_localization', 
                               'function_category', 'label']
        
        required_edge_columns = ['source', 'target', 'weight']
        
        for col in required_node_columns:
            if col not in nodes_df.columns:
                raise ValueError(f"节点数据缺少必要列: {col}")
        
        for col in required_edge_columns:
            if col not in edges_df.columns:
                raise ValueError(f"边数据缺少必要列: {col}")
    
    def _generate_virtual_cell_data(self, num_nodes: int = 1000, num_edges: int = 5000):
        """
        生成虚拟细胞数据，模拟蛋白质-蛋白质相互作用网络
        
        参数:
        - num_nodes: 节点数量
        - num_edges: 边数量
        """
        # 确保原始数据目录存在
        os.makedirs(self.raw_dir, exist_ok=True)
        
        # 生成节点数据（蛋白质）
        node_ids = range(num_nodes)
        
        # 生成蛋白质特征
        # 特征包括：表达水平、分子重量、等电点、亚细胞定位、功能类别
        expression_levels = np.random.normal(5, 2, num_nodes)
        molecular_weights = np.random.uniform(10, 100, num_nodes)
        isoelectric_points = np.random.uniform(4, 10, num_nodes)
        subcellular_localization = np.random.randint(0, 5, num_nodes)  # 0-4表示不同的亚细胞位置
        function_categories = np.random.randint(0, 10, num_nodes)  # 0-9表示不同的功能类别
        
        # 生成标签（蛋白质功能状态）
        labels = np.random.randint(0, 2, num_nodes)  # 0表示正常，1表示异常
        
        # 创建节点DataFrame
        nodes_df = pd.DataFrame({
            'node_id': node_ids,
            'expression_level': expression_levels,
            'molecular_weight': molecular_weights,
            'isoelectric_point': isoelectric_points,
            'subcellular_localization': subcellular_localization,
            'function_category': function_categories,
            'label': labels
        })
        
        # 生成边数据（蛋白质-蛋白质相互作用）
        source_nodes = np.random.randint(0, num_nodes, num_edges)
        target_nodes = np.random.randint(0, num_nodes, num_edges)
        
        # 确保边是无向的，且去除自环
        edges = set()
        for src, tgt in zip(source_nodes, target_nodes):
            if src != tgt:
                edges.add((min(src, tgt), max(src, tgt)))
        
        edges = list(edges)
        source_nodes, target_nodes = zip(*edges) if edges else ([], [])
        
        # 生成边的权重（相互作用强度）
        weights = np.random.uniform(0.1, 1.0, len(edges))
        
        # 创建边DataFrame
        edges_df = pd.DataFrame({
            'source': source_nodes,
            'target': target_nodes,
            'weight': weights
        })
        
        # 保存数据
        nodes_df.to_csv(os.path.join(self.raw_dir, 'nodes.csv'), index=False)
        edges_df.to_csv(os.path.join(self.raw_dir, 'edges.csv'), index=False)
        print(f"生成了虚拟细胞数据: {len(nodes_df)}个节点, {len(edges_df)}条边")
    
    def _process_node_features(self, nodes_df: pd.DataFrame) -> np.ndarray:
        """
        处理节点特征
        
        参数:
        - nodes_df: 节点数据
        
        返回:
        - 处理后的节点特征
        """
        # 选择特征列
        feature_columns = ['expression_level', 'molecular_weight', 'isoelectric_point', 
                          'subcellular_localization', 'function_category']
        
        # 提取特征
        features = nodes_df[feature_columns].values
        
        # 处理缺失值
        features = np.nan_to_num(features)
        
        # 标准化特征
        scaler = StandardScaler()
        features = scaler.fit_transform(features)
        
        return features
    
    def _process_edges(self, edges_df: pd.DataFrame, nodes_df: pd.DataFrame) -> np.ndarray:
        """
        处理边数据
        
        参数:
        - edges_df: 边数据
        - nodes_df: 节点数据
        
        返回:
        - 处理后的边索引
        """
        # 创建节点ID到索引的映射
        node_id_to_idx = {node_id: idx for idx, node_id in enumerate(nodes_df['node_id'])}
        
        # 转换边的源节点和目标节点为索引
        source_indices = []
        target_indices = []
        
        for src, tgt in zip(edges_df['source'], edges_df['target']):
            if src in node_id_to_idx and tgt in node_id_to_idx:
                source_indices.append(node_id_to_idx[src])
                target_indices.append(node_id_to_idx[tgt])
        
        # 构建边索引（PyG格式要求：2xN）
        edge_index = np.array([source_indices, target_indices])
        
        return edge_index
    
    def _process_labels(self, nodes_df: pd.DataFrame) -> np.ndarray:
        """
        处理标签
        
        参数:
        - nodes_df: 节点数据
        
        返回:
        - 处理后的标签
        """
        return nodes_df['label'].values
    
    def len(self) -> int:
        """返回数据集大小"""
        return 1
    
    def get(self, idx: int) -> Data:
        """
        获取数据
        
        参数:
        - idx: 数据索引
        
        返回:
        - 数据对象
        """
        data_path = os.path.join(self.processed_dir, 'data.pt')
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"处理后的数据文件不存在: {data_path}")
        
        data = torch.load(data_path)
        return data

def split_dataset(data: Data, train_ratio: float = 0.6, val_ratio: float = 0.2, test_ratio: float = 0.2) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    划分数据集为训练集、验证集和测试集
    
    参数:
    - data: 数据集
    - train_ratio: 训练集比例
    - val_ratio: 验证集比例
    - test_ratio: 测试集比例
    
    返回:
    - 训练集索引、验证集索引、测试集索引
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("训练集、验证集和测试集的比例之和必须为1.0")
    
    # 生成节点索引
    num_nodes = data.num_nodes
    indices = torch.randperm(num_nodes)
    
    # 计算划分点
    train_size = int(num_nodes * train_ratio)
    val_size = int(num_nodes * val_ratio)
    
    # 划分索引
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size+val_size]
    test_idx = indices[train_size+val_size:]
    
    return train_idx, val_idx, test_idx

def get_virtual_cell_data(root: str = 'data') -> Tuple[Data, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    获取虚拟细胞数据
    
    参数:
    - root: 数据根目录
    
    返回:
    - 数据对象、训练集索引、验证集索引、测试集索引
    """
    dataset = VirtualCellDataset(root)
    data = dataset[0]
    
    # 划分数据集
    train_idx, val_idx, test_idx = split_dataset(data)
    
    return data, train_idx, val_idx, test_idx
