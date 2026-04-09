import pytest
import torch
from torch_geometric.data import Data
from src.models.gcn_model import GCN
from src.models.gat_model import GAT
from src.models.graphsage_model import GraphSAGE

class TestGCN:
    """测试GCN模型"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建测试数据
        self.x = torch.randn(100, 5)  # 100个节点，5维特征
        self.edge_index = torch.randint(0, 100, (2, 200))  # 200条边
        self.data = Data(x=self.x, edge_index=self.edge_index)
        
        # 初始化模型
        self.model = GCN(in_channels=5, hidden_channels=64, out_channels=2, num_layers=3)
    
    def test_model_creation(self):
        """测试模型创建"""
        assert self.model is not None
        assert hasattr(self.model, 'conv_layers')
        assert len(self.model.conv_layers) == 3  # 3层网络
    
    def test_forward_pass(self):
        """测试前向传播"""
        output = self.model(self.data.x, self.data.edge_index)
        assert output.shape == (100, 2)  # 100个节点，2个输出类别

class TestGAT:
    """测试GAT模型"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建测试数据
        self.x = torch.randn(100, 5)  # 100个节点，5维特征
        self.edge_index = torch.randint(0, 100, (2, 200))  # 200条边
        self.data = Data(x=self.x, edge_index=self.edge_index)
        
        # 初始化模型
        self.model = GAT(in_channels=5, hidden_channels=16, out_channels=2, num_layers=3, heads=4)
    
    def test_model_creation(self):
        """测试模型创建"""
        assert self.model is not None
        assert hasattr(self.model, 'conv_layers')
        assert len(self.model.conv_layers) == 3  # 3层网络
        assert hasattr(self.model, 'heads')
        assert self.model.heads == 4
    
    def test_forward_pass(self):
        """测试前向传播"""
        output = self.model(self.data.x, self.data.edge_index)
        assert output.shape == (100, 2)  # 100个节点，2个输出类别

class TestGraphSAGE:
    """测试GraphSAGE模型"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建测试数据
        self.x = torch.randn(100, 5)  # 100个节点，5维特征
        self.edge_index = torch.randint(0, 100, (2, 200))  # 200条边
        self.data = Data(x=self.x, edge_index=self.edge_index)
        
        # 初始化模型
        self.model = GraphSAGE(in_channels=5, hidden_channels=64, out_channels=2, num_layers=3)
    
    def test_model_creation(self):
        """测试模型创建"""
        assert self.model is not None
        assert hasattr(self.model, 'conv_layers')
        assert len(self.model.conv_layers) == 3  # 3层网络
    
    def test_forward_pass(self):
        """测试前向传播"""
        output = self.model(self.data.x, self.data.edge_index)
        assert output.shape == (100, 2)  # 100个节点，2个输出类别
