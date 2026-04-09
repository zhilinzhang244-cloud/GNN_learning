import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
import numpy as np
import os
import json
import traceback
from typing import Dict, List, Any, Tuple, Optional
from torch_geometric.data import Data
from src.config.config import ModelConfig

def safe_join(base: str, *paths) -> str:
    """
    安全的路径拼接，避免路径遍历攻击
    
    参数:
    - base: 基础路径
    - paths: 要拼接的路径部分
    
    返回:
    - 安全拼接后的路径
    """
    result = base
    for path in paths:
        # 确保路径部分不包含路径遍历字符
        if '..' in path or '//' in path:
            raise ValueError(f"不安全的路径部分: {path}")
        result = os.path.normpath(os.path.join(result, path))
    
    # 确保结果路径在基础路径内
    if not os.path.commonpath([base, result]) == base:
        raise ValueError("路径遍历检测到")
    
    return result

class Trainer:
    """
    训练器类
    用于训练和评估图神经网络模型
    """
    def __init__(self, model: nn.Module, data: Data, train_idx: torch.Tensor, 
                 val_idx: torch.Tensor, test_idx: torch.Tensor, config: ModelConfig):
        """
        初始化训练器
        
        参数:
        - model: 要训练的模型
        - data: 数据集
        - train_idx: 训练集索引
        - val_idx: 验证集索引
        - test_idx: 测试集索引
        - config: 配置参数
        
        异常:
        - ValueError: 如果输入参数无效
        """
        # 参数验证
        if not isinstance(model, nn.Module):
            raise ValueError("model必须是nn.Module的实例")
        if not isinstance(data, Data):
            raise ValueError("data必须是Data的实例")
        if not isinstance(train_idx, torch.Tensor):
            raise ValueError("train_idx必须是torch.Tensor的实例")
        if not isinstance(val_idx, torch.Tensor):
            raise ValueError("val_idx必须是torch.Tensor的实例")
        if not isinstance(test_idx, torch.Tensor):
            raise ValueError("test_idx必须是torch.Tensor的实例")
        if not isinstance(config, ModelConfig):
            raise ValueError("config必须是ModelConfig的实例")
        
        # 数据验证
        if data.x is None:
            raise ValueError("数据中没有节点特征")
        if data.y is None:
            raise ValueError("数据中没有节点标签")
        if data.edge_index is None:
            raise ValueError("数据中没有边索引")
        
        self.model = model
        self.data = data
        self.train_idx = train_idx
        self.val_idx = val_idx
        self.test_idx = test_idx
        self.config = config
        
        # 设备选择
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"使用设备: {self.device}")
        
        try:
            # 移动模型和数据到设备
            self.model.to(self.device)
            self.data = self.data.to(self.device)
            self.train_idx = self.train_idx.to(self.device)
            self.val_idx = self.val_idx.to(self.device)
            self.test_idx = self.test_idx.to(self.device)
        except Exception as e:
            print(f"移动数据到设备时出错: {e}")
            # 回退到CPU
            self.device = torch.device('cpu')
            print("回退到CPU设备")
            self.model.to(self.device)
            self.data = self.data.to(self.device)
            self.train_idx = self.train_idx.to(self.device)
            self.val_idx = self.val_idx.to(self.device)
            self.test_idx = self.test_idx.to(self.device)
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 优化器
        try:
            self.optimizer = optim.Adam(
                self.model.parameters(), 
                lr=config.lr, 
                weight_decay=config.weight_decay
            )
        except Exception as e:
            print(f"创建优化器时出错: {e}")
            # 使用默认参数
            print("使用默认优化器参数")
            self.optimizer = optim.Adam(self.model.parameters())
        
        # 学习率调度器
        try:
            self.scheduler = optim.lr_scheduler.StepLR(
                self.optimizer, 
                step_size=config.step_size, 
                gamma=config.gamma
            )
        except Exception as e:
            print(f"创建学习率调度器时出错: {e}")
            # 不使用调度器
            print("不使用学习率调度器")
            self.scheduler = None
        
        # 模型保存目录
        self.model_dir = config.model_dir
        try:
            # 确保模型目录路径安全
            os.makedirs(self.model_dir, exist_ok=True)
        except Exception as e:
            print(f"创建模型目录时出错: {e}")
            # 使用当前目录
            self.model_dir = "."
            print(f"使用当前目录作为模型保存目录: {self.model_dir}")
        
        # 训练历史
        self.train_history = {
            'loss': [],
            'val_acc': [],
            'val_f1': [],
            'val_auc': []
        }
        
        # 混合精度训练
        self.use_amp = torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        print(f"混合精度训练: {'启用' if self.use_amp else '禁用'}")
    
    def train(self) -> Tuple[float, float, float]:
        """
        训练模型
        
        返回:
        - 测试集准确率、F1分数、ROC-AUC分数
        """
        best_val_acc = 0.0
        best_model_path = None
        
        try:
            for epoch in range(self.config.epochs):
                # 训练模式
                self.model.train()
                
                try:
                    # 前向传播
                    if self.use_amp:
                        with autocast():
                            out = self.model(self.data.x, self.data.edge_index)
                            loss = self.criterion(out[self.train_idx], self.data.y[self.train_idx])
                        
                        # 反向传播
                        self.optimizer.zero_grad()
                        self.scaler.scale(loss).backward()
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        out = self.model(self.data.x, self.data.edge_index)
                        loss = self.criterion(out[self.train_idx], self.data.y[self.train_idx])
                        
                        # 反向传播
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
                    
                    # 学习率调度
                    if self.scheduler is not None:
                        self.scheduler.step()
                    
                    # 验证
                    val_acc, val_f1, val_auc = self.evaluate(self.val_idx)
                    
                    # 记录训练历史
                    self.train_history['loss'].append(loss.item())
                    self.train_history['val_acc'].append(val_acc)
                    self.train_history['val_f1'].append(val_f1)
                    self.train_history['val_auc'].append(val_auc)
                    
                    # 打印训练信息
                    print(f'Epoch: {epoch+1:03d}, Loss: {loss.item():.4f}, Val Acc: {val_acc:.4f}, ' 
                          f'Val F1: {val_f1:.4f}, Val AUC: {val_auc:.4f}')
                    
                    # 保存最佳模型
                    if val_acc > best_val_acc:
                        best_val_acc = val_acc
                        model_filename = f"best_model_epoch_{epoch+1}.pt"
                        try:
                            model_path = safe_join(self.model_dir, model_filename)
                            torch.save(self.model.state_dict(), model_path)
                            best_model_path = model_path
                            print(f"最佳模型已保存到: {model_path}")
                        except Exception as e:
                            print(f"保存模型时出错: {e}")
                except Exception as e:
                    print(f"训练过程中出错: {e}")
                    print("继续下一个epoch")
                    continue
            
            # 加载最佳模型并测试
            if best_model_path:
                try:
                    self.model.load_state_dict(torch.load(best_model_path, map_location=self.device))
                    print(f"加载最佳模型: {best_model_path}")
                except Exception as e:
                    print(f"加载模型时出错: {e}")
            
            test_acc, test_f1, test_auc = self.evaluate(self.test_idx)
            print(f'Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}, Test AUC: {test_auc:.4f}')
            
            # 保存训练历史
            history_filename = "train_history.json"
            try:
                history_path = safe_join(self.model_dir, history_filename)
                with open(history_path, 'w') as f:
                    json.dump(self.train_history, f, indent=2)
                print(f"训练历史已保存到: {history_path}")
            except Exception as e:
                print(f"保存训练历史时出错: {e}")
            
            return test_acc, test_f1, test_auc
        except Exception as e:
            print(f"训练过程中发生严重错误: {e}")
            traceback.print_exc()
            # 返回默认值
            return 0.0, 0.0, 0.0
    
    def evaluate(self, idx: torch.Tensor) -> Tuple[float, float, float]:
        """
        评估模型
        
        参数:
        - idx: 评估数据集的索引
        
        返回:
        - 准确率、F1分数、ROC-AUC分数
        """
        # 评估模式
        self.model.eval()
        
        try:
            with torch.no_grad():
                # 前向传播
                if self.use_amp:
                    with autocast():
                        out = self.model(self.data.x, self.data.edge_index)
                else:
                    out = self.model(self.data.x, self.data.edge_index)
                
                # 计算预测值
                pred = out[idx].argmax(dim=1)
                y_true = self.data.y[idx].cpu().numpy()
                y_pred = pred.cpu().numpy()
                y_score = out[idx][:, 1].cpu().numpy()
                
                # 计算评估指标
                acc = accuracy_score(y_true, y_pred)
                f1 = f1_score(y_true, y_pred, average='binary')
                auc = roc_auc_score(y_true, y_score)
            
            return acc, f1, auc
        except Exception as e:
            print(f"评估过程中出错: {e}")
            # 返回默认值
            return 0.0, 0.0, 0.0
    
    def save_model(self, filename: str) -> Optional[str]:
        """
        保存模型
        
        参数:
        - filename: 模型文件名
        
        返回:
        - 模型保存路径，如果保存失败则返回None
        """
        try:
            # 确保文件名安全
            if not filename.endswith('.pt'):
                filename += '.pt'
            
            path = safe_join(self.model_dir, filename)
            torch.save(self.model.state_dict(), path)
            print(f"模型已保存到: {path}")
            return path
        except Exception as e:
            print(f"保存模型时出错: {e}")
            return None
    
    def load_model(self, filename: str) -> bool:
        """
        加载模型
        
        参数:
        - filename: 模型文件名
        
        返回:
        - 是否加载成功
        """
        try:
            # 确保文件名安全
            if not filename.endswith('.pt'):
                filename += '.pt'
            
            path = safe_join(self.model_dir, filename)
            if not os.path.exists(path):
                print(f"模型文件不存在: {path}")
                return False
            
            # 安全加载模型，指定设备
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            print(f"模型已从: {path} 加载")
            return True
        except Exception as e:
            print(f"加载模型时出错: {e}")
            return False

def train_model(model_name: str, data: Data, train_idx: torch.Tensor, 
                val_idx: torch.Tensor, test_idx: torch.Tensor, config: ModelConfig) -> Dict[str, Any]:
    """
    训练指定模型
    
    参数:
    - model_name: 模型名称 ('gcn', 'gat', 'graphsage')
    - data: 数据集
    - train_idx: 训练集索引
    - val_idx: 验证集索引
    - test_idx: 测试集索引
    - config: 配置参数
    
    返回:
    - 测试集评估结果
    """
    # 验证模型名称
    valid_model_names = ['gcn', 'gat', 'graphsage']
    if model_name not in valid_model_names:
        raise ValueError(f"无效的模型名称: {model_name}，有效的模型名称为: {valid_model_names}")
    
    try:
        # 导入模型
        if model_name == 'gcn':
            from src.models.gcn_model import GCN
            model = GCN(
                in_channels=data.x.shape[1],
                hidden_channels=config.hidden_channels,
                out_channels=config.out_channels,
                num_layers=config.num_layers,
                dropout=config.dropout
            )
        elif model_name == 'gat':
            from src.models.gat_model import GAT
            model = GAT(
                in_channels=data.x.shape[1],
                hidden_channels=config.hidden_channels,
                out_channels=config.out_channels,
                num_layers=config.num_layers,
                heads=config.heads,
                dropout=config.dropout
            )
        elif model_name == 'graphsage':
            from src.models.graphsage_model import GraphSAGE
            model = GraphSAGE(
                in_channels=data.x.shape[1],
                hidden_channels=config.hidden_channels,
                out_channels=config.out_channels,
                num_layers=config.num_layers,
                dropout=config.dropout
            )
        
        # 创建训练器
        trainer = Trainer(model, data, train_idx, val_idx, test_idx, config)
        
        # 训练模型
        test_acc, test_f1, test_auc = trainer.train()
        
        return {
            'model_name': model_name,
            'accuracy': test_acc,
            'f1_score': test_f1,
            'roc_auc': test_auc
        }
    except Exception as e:
        print(f"训练{model_name}模型时出错: {e}")
        traceback.print_exc()
        # 返回默认结果
        return {
            'model_name': model_name,
            'accuracy': 0.0,
            'f1_score': 0.0,
            'roc_auc': 0.0
        }

def compare_models(data: Data, train_idx: torch.Tensor, val_idx: torch.Tensor, 
                   test_idx: torch.Tensor, config: ModelConfig) -> List[Dict[str, Any]]:
    """
    比较三种模型的性能
    
    参数:
    - data: 数据集
    - train_idx: 训练集索引
    - val_idx: 验证集索引
    - test_idx: 测试集索引
    - config: 配置参数
    
    返回:
    - 模型性能比较结果
    """
    results = []
    
    # 训练并评估GCN
    print("\n=== 训练GCN模型 ===")
    gcn_result = train_model('gcn', data, train_idx, val_idx, test_idx, config)
    results.append(gcn_result)
    
    # 训练并评估GAT
    print("\n=== 训练GAT模型 ===")
    gat_result = train_model('gat', data, train_idx, val_idx, test_idx, config)
    results.append(gat_result)
    
    # 训练并评估GraphSAGE
    print("\n=== 训练GraphSAGE模型 ===")
    graphsage_result = train_model('graphsage', data, train_idx, val_idx, test_idx, config)
    results.append(graphsage_result)
    
    # 打印比较结果
    print("\n=== 模型性能比较 ===")
    print(f"{'模型':<10} {'准确率':<10} {'F1分数':<10} {'ROC-AUC':<10}")
    print("-" * 40)
    for result in results:
        print(f"{result['model_name']:<10} {result['accuracy']:.4f}     {result['f1_score']:.4f}     {result['roc_auc']:.4f}")
    
    return results
