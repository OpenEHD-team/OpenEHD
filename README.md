# OpenEHD

多模态幻觉检测工具。

输入图片、问题和候选回答，通过 FAC、LRA 和 HRA 输出证据、可疑片段和风险分数。
提供单条网页检测、批量检测、字段适配、结果导出及断点续跑。

## 发布内容

包含运行代码和自制几何图形示例。模型权重、完整数据、历史输出、
缓存和备份已排除。项目内附修改后的 MHALO 运行代码。

## 环境

原部署使用 Linux、Python 3.10、PyTorch 2.8.0、Transformers 4.55.0，
GPU 为 A100 80GB。显存需求随权重、文本长度和图片变化。

    conda create -n hallucination-demo python=3.10 pip
    conda activate hallucination-demo
    python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r requirements.txt
    python -m pip check

CUDA 12.8 安装命令适用于匹配的驱动，请按目标设备选择 PyTorch 构建。
XLSX 输入需另装 openpyxl。依赖版本来自原部署记录，干净环境兼容性
仍需验证。自动适配可能加载另一份模型，可用 --adapter-backend rules
切换为规则适配。

## 准备本地模型

本仓库发布代码、配置及少量示例，运行推理需要使用者自行准备兼容的
FAC/LRA 检查点和 HRA V4 权重，并在 demo_config.json 中配置本地路径。
模型资源的获取和使用遵循其各自许可。

目录结构：

    OpenEHD/
    ├── app.py
    ├── demo_config.json
    ├── MHALO/
    │   ├── faithscore.py
    │   └── evaluate/src/
    │       ├── config.py
    │       ├── local_models.py
    │       └── local_models_fac1.py
    └── models/
        ├── output_hacl_7types/
        │   ├── config.json
        │   ├── model.safetensors.index.json
        │   ├── model-00001-of-00007.safetensors
        │   ├── ... 其余分片，共7份
        │   ├── tokenizer_config.json
        │   ├── tokenizer.json
        │   └── ... 分词器、processor及预处理相关文件
        └── hra_model_v4/
            ├── hra_agent_v4.pth
            ├── config.json
            └── scaler.json

FAC/LRA 本地模型目录应包含完整检查点配套文件。检查软链接是否有效，
避免解压后多出一层目录。HRA 权重、config.json 和 scaler.json 必须来自
同一版本。

在 demo_config.json 中设置以下字段，并保留其余配置：

    {
      "mhalo_root": "MHALO",
      "model_path": "models/output_hacl_7types",
      "lra_model_path": "",
      "hra_model_path": "models/hra_model_v4"
    }

路径相对项目根目录，也可填写目标机器上的绝对路径。
lra_model_path 留空时 FAC/LRA 共享权重；使用不同检查点时填写另一目录，
并预留两套模型的显存。MHALO_ROOT、HACL_MODEL_PATH、LRA_MODEL_PATH
环境变量会覆盖对应配置，迁移时应检查旧环境变量。

在运行环境的终端使用 nvidia-smi 查看显存后选择 GPU，例如：

    export CUDA_VISIBLE_DEVICES=GPU-替换为实际GPU完整UUID
    python run_demo.py --check
    python run_demo.py

实际 GPU 推理成功后可启动下方网页或批量入口。--check 仅做路径检查。


## 单条检测

    python run_demo.py --check
    python -m streamlit run app.py

访问 http://localhost:8501。远程运行需转发端口。
选择自带示例或上传图片，填写问题和回答后开始检测。
--check 只检查路径，实际推理需运行确认。
命令行示例使用 python run_demo.py，结果写入 outputs/。

## 批量检测

默认字段为 sample_id、image_path、question、model_answer。
model_answer 填写待检测回答。支持 CSV、JSON 列表、JSONL，以及安装
openpyxl 后的 XLSX。图片相对路径以输入文件目录为基准。

    python run_batch.py --input examples/batch.json --check
    python run_batch.py --input examples/batch.json --output outputs/example_batch
    python run_batch.py --input examples/batch.json --output outputs/example_batch --resume --retry-failed

网页侧栏提供批量模式，可上传文件或填写服务器文件路径。
输入、配置或代码变化后使用新输出目录。
通过 CUDA_VISIBLE_DEVICES 指定目标 GPU 的完整 UUID。

results.json 保存完整结果，predictions.csv 保存汇总，
summary.json 记录处理数量，manifest.json 用于续跑核对。
错误、待定及空人工标签应单独统计。

## 结果解释

- FAC 输出整段回答支持分数、三分类判断、类型和解释。
- LRA 输出幻觉判断、采样统计及可疑片段。
- HRA 基于六项特征输出风险分数，阈值由 hra_threshold 设置。

当前 HRA 将训练时的 1-F1M 替换为在线采样比例，适配效果需验证。
风险分数未经外部概率校准。FAITHSCORE 原子事实评测属于另行接入流程。

本发布基于 Demo_pack_20261126。后续三种子与 FAITHSCORE 独立脚本
未纳入此版本，实验指标需配套评测代码和标注另行计算。

## 验证与许可

发布整理执行源码语法、JSON、示例图片及字段适配检查。
本次未加载 GPU 模型，尚未在全新 Linux 环境验证完整安装与推理。

Demo 自有部分选择 MIT 许可，见 LICENSE。外部代码、模型和数据
分别遵循其许可，见 THIRD_PARTY_NOTICES.md。
