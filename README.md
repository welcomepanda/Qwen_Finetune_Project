# 🚀 Qwen2.5-7B QLoRA 指令微调实战项目

本项目记录了在单卡 **NVIDIA RTX 3090 (24GB)** 环境下，使用 **LLaMA-Factory** 框架与 **QLoRA (4-bit 量化)** 技术，对 `Qwen2.5-7B-Instruct` 模型进行专属指令微调的完整流程。

项目涵盖：**环境排雷适配**、**数据清洗构建**、**显存极限优化**、**推理效果评测**。针对前沿的 CUDA 12.8 环境进行了深度的底层依赖修复，最终在有限显存下成功跑通了 7B 模型的微调闭环。

---

## 💡 核心亮点 (Highlights)

*   **🔧 底层环境适配与排雷**：在极新的 `CUDA 12.8` 驱动环境下，成功解决 4-bit 量化库 `bitsandbytes` 加载崩溃问题，并修复了新版 `Transformers` 与框架代码的版本冲突。
*   **📉 极致显存控制**：通过组合使用 **4-bit 量化、梯度累积、梯度检查点**，将 7B 模型训练/推理的显存峰值稳定控制在 **16GB 左右**，彻底规避 24GB 显卡的 OOM（显存溢出）风险。
*   **📊 标准化数据工程**：手写 Python 脚本从开源数据集中清洗、随机抽样，构建高质量 SFT 数据集，并严格划分训练集与测试集。
*   **🎯 指令遵循度显著提升**：微调后的模型在代码生成任务上，能 100% 稳定输出规范的 Markdown 代码块，并主动附带详尽的中文 Docstring 注释。

---

## 🛠️ 硬件与软件环境

*   **GPU**: NVIDIA RTX 3090 (24GB) * 1
*   **OS**: Linux (Ubuntu)
*   **驱动环境**: CUDA 12.8, Python 3.12
*   **核心依赖**: PyTorch 2.9.0+cu128, Transformers >=4.55.0, PEFT >=0.18.0, LLaMA-Factory

---

## 🚧 踩坑与解决记录 (Troubleshooting)

在实际部署中，由于服务器环境较新，遇到了多个致命报错，最终通过查阅日志与源码成功解决：

1.  **`bitsandbytes` 量化库加载失败 (`PackageNotFoundError`)**
    *   **原因**：库的预编译版本与 CUDA 12.8 不匹配。
    *   **解决**：通过 `export BNB_CUDA_VERSION=124` 强制调用兼容底层版本，并重装最新版 `bitsandbytes`。
2.  **梯度检查点参数冲突 (`TypeError: unexpected keyword argument 'every_n_layers'`)**
    *   **原因**：新版 `Transformers` 引入了新参数，导致 LLaMA-Factory 的旧版代码崩溃。
    *   **解决**：执行 `git pull` 更新框架代码，锁定 `transformers>=4.55.0` 且 `peft>=0.18.0`，并在配置中禁用 `unsloth` 加速。
3.  **Unsloth 加速引擎引发崩溃**
    *   **解决**：在训练额外参数中显式传入 `"use_unsloth": false`，改用原生的 `torch SDPA` 加速。

---

## 📊 数据构建与训练参数

*   **数据准备**：使用 `process_data.py` 脚本，从 Alpaca-zh 数据集中随机抽取 **400 条**作为训练集（`my_train_data.json`），独立划分 **50 条**作为测试集。
*   **微调策略**：
    *   微调方法：**LoRA** (Rank=64)
    *   量化等级：**4-bit** (NF4)
    *   学习率：`2e-4` | 训练轮数：`3.0`
    *   Batch Size：`2` | 梯度累积步数：`8`
    *   **Gradient Checkpointing**：开启（节约显存核心）

---

## 🏆 效果展示与性能监控

### 1. 指令遵循度对比
以下是对同一 Prompt（*“创建一个函数，返回两个数字的和”*）的前后对比：

| 🔴 微调前 (Base Model) | 🟢 微调后 (LoRA Model) |
| :---: | :---: |
| 代码格式松散，缺乏规范说明 | 规范 Markdown 格式，自带详细中文注释 |
| ![Before](./screenshots/01_before_finetune.png) | ![After](./screenshots/02_after_finetune.png) |

### 2. 资源占用监控 (单卡 3090)
使用 `nvidia-smi` 监控，模型加载与推理期间，GPU 利用率满载 (100%)，显存占用稳定在 **15.9GB / 24.5GB**。

![GPU Memory](./screenshots/03_gpu_memory.png)

### 3. 训练收敛曲线
模型在 3 个 Epoch 内平稳收敛，Loss 稳定下降。

![Training Loss](./screenshots/04_training_loss.png)

---

## 🚀 快速复现指南 (Quick Start)

如果你也想在本地跑通该项目，请参考以下核心命令：

### 1. 启动 WebUI 界面进行可视化微调：
```bash
conda activate lf_env
export BNB_CUDA_VERSION=124
CUDA_VISIBLE_DEVICES=1 llamafactory-cli webui
```

### 2. 命令行直接加载 LoRA 权重进行对话测试：
```bash
CUDA_VISIBLE_DEVICES=1 llamafactory-cli chat \
    --model_name_or_path /path/to/Qwen2.5-7B-Instruct \
    --adapter_name_or_path /path/to/saves/lora/train_xxx \
    --template qwen \
    --finetuning_type lora
```
---
### ⭐如果这个项目的排坑记录对你有帮助，欢迎点个 Star！
