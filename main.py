import os
import torch
import json
import traceback
from src.data.data_preprocessor import get_virtual_cell_data
from src.utils.trainer import compare_models
from src.config.config import ModelConfig

def main():
    """
    主函数
    用于运行整个虚拟细胞图神经网络项目
    """
    try:
        # 初始化配置
        config = ModelConfig()
        
        # 确保目录存在
        config.ensure_directories()
        
        # 获取数据
        print("加载虚拟细胞数据...")
        data, train_idx, val_idx, test_idx = get_virtual_cell_data(root=config.data_dir)
        
        # 打印数据信息
        print(f"数据加载完成: {data.num_nodes}个节点, {data.num_edges}条边")
        print(f"训练集大小: {len(train_idx)}, 验证集大小: {len(val_idx)}, 测试集大小: {len(test_idx)}")
        print(f"节点特征维度: {data.x.shape[1]}")
        print(f"标签分布: {torch.bincount(data.y)}")
        
        # 验证数据完整性
        if data.num_nodes == 0:
            raise ValueError("数据集中没有节点")
        if data.num_edges == 0:
            raise ValueError("数据集中没有边")
        if data.x is None:
            raise ValueError("节点特征为空")
        if data.y is None:
            raise ValueError("节点标签为空")
        
        # 比较三种模型
        print("开始比较模型性能...")
        results = compare_models(data, train_idx, val_idx, test_idx, config)
        
        # 保存结果
        print("保存结果...")
        try:
            with open(config.results_path, 'w') as f:
                json.dump(results, f, indent=2)
            print(f"结果已保存到: {config.results_path}")
        except Exception as e:
            print(f"保存结果时出错: {e}")
            # 继续执行，不中断程序
        
        print("所有模型训练和评估完成！")
        
    except Exception as e:
        print(f"执行过程中出错: {e}")
        print("详细错误信息:")
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == '__main__':
    exit(main())
