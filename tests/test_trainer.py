import tempfile
import pytest
import torch
from torch_geometric.data import Data
from src.models.gcn_model import GCN
from src.utils.trainer import Trainer, train_model, compare_models
from src.config.config import ModelConfig

class TestTrainer:
    """测试训练器类"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建测试数据
        self.x = torch.randn(100, 5)  # 100个节点，5维特征
        self.edge_index = torch.randint(0, 100, (2, 200))  # 200条边
        self.y = torch.randint(0, 2, (100,))  # 二分类标签
        self.data = Data(x=self.x, edge_index=self.edge_index, y=self.y)
        
        # 创建数据集索引
        self.train_idx = torch.arange(60)
        self.val_idx = torch.arange(60, 80)
        self.test_idx = torch.arange(80, 100)
        
        # 初始化模型
        self.model = GCN(in_channels=5, hidden_channels=64, out_channels=2, num_layers=3)
        
        # 初始化配置
        self.config = ModelConfig()
        self.config.epochs = 5  # 减少测试时间
    
    def test_trainer_creation(self):
        """测试训练器创建"""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.config.model_dir = temp_dir
            trainer = Trainer(self.model, self.data, self.train_idx, self.val_idx, self.test_idx, self.config)
            assert trainer is not None
            assert trainer.model == self.model
            assert trainer.data == self.data
    
    def test_train(self):
        """测试训练过程"""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.config.model_dir = temp_dir
            trainer = Trainer(self.model, self.data, self.train_idx, self.val_idx, self.test_idx, self.config)
            test_acc, test_f1, test_auc = trainer.train()
            assert 0 <= test_acc <= 1
            assert 0 <= test_f1 <= 1
            assert 0 <= test_auc <= 1

class TestTrainModel:
    """测试训练模型函数"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建测试数据
        self.x = torch.randn(100, 5)  # 100个节点，5维特征
        self.edge_index = torch.randint(0, 100, (2, 200))  # 200条边
        self.y = torch.randint(0, 2, (100,))  # 二分类标签
        self.data = Data(x=self.x, edge_index=self.edge_index, y=self.y)
        
        # 创建数据集索引
        self.train_idx = torch.arange(60)
        self.val_idx = torch.arange(60, 80)
        self.test_idx = torch.arange(80, 100)
        
        # 初始化配置
        self.config = ModelConfig()
        self.config.epochs = 5  # 减少测试时间
    
    def test_train_model(self):
        """测试训练模型函数"""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.config.model_dir = temp_dir
            result = train_model('gcn', self.data, self.train_idx, self.val_idx, self.test_idx, self.config)
            assert result is not None
            assert 'model_name' in result
            assert 'accuracy' in result
            assert 'f1_score' in result
            assert 'roc_auc' in result
            assert 0 <= result['accuracy'] <= 1
            assert 0 <= result['f1_score'] <= 1
            assert 0 <= result['roc_auc'] <= 1

class TestCompareModels:
    """测试比较模型函数"""
    
    def setup_method(self):
        """设置测试环境"""
        # 创建测试数据
        self.x = torch.randn(100, 5)  # 100个节点，5维特征
        self.edge_index = torch.randint(0, 100, (2, 200))  # 200条边
        self.y = torch.randint(0, 2, (100,))  # 二分类标签
        self.data = Data(x=self.x, edge_index=self.edge_index, y=self.y)
        
        # 创建数据集索引
        self.train_idx = torch.arange(60)
        self.val_idx = torch.arange(60, 80)
        self.test_idx = torch.arange(80, 100)
        
        # 初始化配置
        self.config = ModelConfig()
        self.config.epochs = 5  # 减少测试时间
    
    def test_compare_models(self):
        """测试比较模型函数"""
        with tempfile.TemporaryDirectory() as temp_dir:
            self.config.model_dir = temp_dir
            results = compare_models(self.data, self.train_idx, self.val_idx, self.test_idx, self.config)
            assert results is not None
            assert len(results) == 3  # 三种模型
            for result in results:
                assert 'model_name' in result
                assert 'accuracy' in result
                assert 'f1_score' in result
                assert 'roc_auc' in result
                assert 0 <= result['accuracy'] <= 1
                assert 0 <= result['f1_score'] <= 1
                assert 0 <= result['roc_auc'] <= 1
