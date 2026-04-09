import torch
import torch.nn as nn
from torch_geometric.nn import SAGEConv
from typing import List

class GraphSAGE(torch.nn.Module):
    """
    GraphSAGE模型
    用于处理图结构数据，通过采样邻居节点来聚合信息
    """
    def __init__(self, in_channels: int, hidden_channels: int, out_channels: int, 
                 num_layers: int = 2, dropout: float = 0.5):
        """
        初始化GraphSAGE模型
        
        参数:
        - in_channels: 输入特征维度
        - hidden_channels: 隐藏层特征维度
        - out_channels: 输出特征维度（分类类别数）
        - num_layers: 网络层数
        - dropout: Dropout概率
        """
        super(GraphSAGE, self).__init__()
        
        # 存储参数
        self.num_layers = num_layers
        self.dropout = dropout
        
        # 构建网络层
        self.conv_layers = nn.ModuleList()
        
        # 输入层
        self.conv_layers.append(SAGEConv(in_channels, hidden_channels))
        
        # 隐藏层
        for _ in range(num_layers - 2):
            self.conv_layers.append(SAGEConv(hidden_channels, hidden_channels))
        
        # 输出层
        self.conv_layers.append(SAGEConv(hidden_channels, out_channels))
        
        # 激活函数
        self.relu = nn.ReLU()
        
    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        参数:
        - x: 节点特征 [num_nodes, in_channels]
        - edge_index: 边索引 [2, num_edges]
        
        返回:
        - 节点预测值 [num_nodes, out_channels]
        """
        # 前向传播
        for i, conv in enumerate(self.conv_layers):
            # 应用GraphSAGE卷积
            x = conv(x, edge_index)
            
            # 除了最后一层，其他层后添加激活函数和Dropout
            if i != len(self.conv_layers) - 1:
                x = self.relu(x)
                x = nn.functional.dropout(x, p=self.dropout, training=self.training)
        
        return x

if __name__ == '__main__':
    # 测试模型
    import torch
    from torch_geometric.data import Data
    
    # 创建测试数据
    x = torch.randn(100, 5)  # 100个节点，5维特征
    edge_index = torch.randint(0, 100, (2, 200))  # 200条边
    data = Data(x=x, edge_index=edge_index)
    
    # 初始化模型
    model = GraphSAGE(in_channels=5, hidden_channels=64, out_channels=2, num_layers=3)
    
    # 测试前向传播
    output = model(data.x, data.edge_index)
    print(f"GraphSAGE模型输出形状: {output.shape}")
    print(f"模型参数量: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
