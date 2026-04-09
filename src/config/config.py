import os
from dataclasses import dataclass, field
from typing import Dict, Any

@dataclass
class ModelConfig:
    """模型配置"""
    # 通用参数
    lr: float = 0.01
    weight_decay: float = 5e-4
    epochs: int = 100
    step_size: int = 50
    gamma: float = 0.5
    hidden_channels: int = 64
    out_channels: int = 2
    num_layers: int = 3
    dropout: float = 0.5
    
    # GAT特有参数
    heads: int = 4
    
    # 路径参数
    model_dir: str = "models"
    data_dir: str = "data"
    results_path: str = "results.json"

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return {
            "lr": self.lr,
            "weight_decay": self.weight_decay,
            "epochs": self.epochs,
            "step_size": self.step_size,
            "gamma": self.gamma,
            "hidden_channels": self.hidden_channels,
            "out_channels": self.out_channels,
            "num_layers": self.num_layers,
            "dropout": self.dropout,
            "heads": self.heads,
            "model_dir": self.model_dir,
            "data_dir": self.data_dir,
            "results_path": self.results_path
        }

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """从字典创建配置"""
        return cls(**config_dict)

    def ensure_directories(self):
        """确保目录存在"""
        os.makedirs(self.model_dir, exist_ok=True)
        os.makedirs(self.data_dir, exist_ok=True)
