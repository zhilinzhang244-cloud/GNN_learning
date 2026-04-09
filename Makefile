# 虚拟细胞图神经网络项目构建脚本

# 环境变量
PYTHON = python
PIP = pip
CONDA = conda

# 目标
.PHONY: all install install-conda run lint format test clean

# 默认目标
all: install

# 使用pip安装依赖
install:
	@echo "使用pip安装依赖..."
	@$(PIP) install -r requirements.txt

# 使用conda创建环境
install-conda:
	@echo "使用conda创建环境..."
	@$(CONDA) env create -f environment.yml
	@echo "环境创建完成，请运行: conda activate virtual-cell-gcn"

# 运行项目
run:
	@echo "运行项目..."
	@$(PYTHON) main.py

# 代码质量检查
lint:
	@echo "运行代码质量检查..."
	@flake8 src/
	@echo "代码质量检查完成"

# 代码格式化
format:
	@echo "格式化代码..."
	@black src/
	@isort src/
	@echo "代码格式化完成"

# 运行测试
test:
	@echo "运行测试..."
	@pytest tests/
	@echo "测试完成"

# 清理生成的文件
clean:
	@echo "清理生成的文件..."
	@rm -rf __pycache__
	@rm -rf src/__pycache__
	@rm -rf src/*/__pycache__
	@rm -rf data/
	@rm -rf models/
	@rm -f results.json
	@echo "清理完成"
