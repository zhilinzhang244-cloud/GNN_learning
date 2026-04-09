import os
import tempfile
import pytest
import torch
from src.data.data_preprocessor import VirtualCellDataset, split_dataset, get_virtual_cell_data

class TestVirtualCellDataset:
    """测试虚拟细胞数据集类"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建临时目录
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset = VirtualCellDataset(root=self.temp_dir.name)
    
    def teardown_method(self):
        """清理测试环境"""
        # 清理临时目录
        self.temp_dir.cleanup()
    
    def test_dataset_creation(self):
        """测试数据集创建"""
        # 测试数据集长度
        assert self.dataset.len() == 1
        
        # 测试获取数据
        data = self.dataset[0]
        assert data is not None
        assert data.x is not None
        assert data.edge_index is not None
        assert data.y is not None
    
    def test_data_shape(self):
        """测试数据形状"""
        data = self.dataset[0]
        # 检查节点特征维度
        assert data.x.shape[1] == 5  # 5个特征
        # 检查边索引形状
        assert data.edge_index.shape[0] == 2  # 2xN
        # 检查标签形状
        assert data.y.shape[0] == data.x.shape[0]  # 每个节点一个标签

class TestSplitDataset:
    """测试数据集划分函数"""
    
    def test_split_dataset(self):
        """测试数据集划分"""
        # 创建测试数据
        import torch
        from torch_geometric.data import Data
        
        x = torch.randn(100, 5)
        edge_index = torch.randint(0, 100, (2, 200))
        y = torch.randint(0, 2, (100,))
        data = Data(x=x, edge_index=edge_index, y=y)
        
        # 划分数据集
        train_idx, val_idx, test_idx = split_dataset(data, train_ratio=0.6, val_ratio=0.2, test_ratio=0.2)
        
        # 检查划分比例
        assert len(train_idx) == 60
        assert len(val_idx) == 20
        assert len(test_idx) == 20
        
        # 检查索引不重叠
        assert len(set(train_idx.tolist()) & set(val_idx.tolist())) == 0
        assert len(set(train_idx.tolist()) & set(test_idx.tolist())) == 0
        assert len(set(val_idx.tolist()) & set(test_idx.tolist())) == 0

class TestGetVirtualCellData:
    """测试获取虚拟细胞数据函数"""
    
    def test_get_virtual_cell_data(self):
        """测试获取虚拟细胞数据"""
        with tempfile.TemporaryDirectory() as temp_dir:
            data, train_idx, val_idx, test_idx = get_virtual_cell_data(root=temp_dir)
            
            # 检查返回值
            assert data is not None
            assert train_idx is not None
            assert val_idx is not None
            assert test_idx is not None
            
            # 检查数据形状
            assert data.x is not None
            assert data.edge_index is not None
            assert data.y is not None
            
            # 检查划分比例
            total_nodes = data.num_nodes
            assert len(train_idx) == int(total_nodes * 0.6)
            assert len(val_idx) == int(total_nodes * 0.2)
            assert len(test_idx) == int(total_nodes * 0.2)
