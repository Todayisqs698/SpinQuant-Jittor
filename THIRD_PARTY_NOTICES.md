# Third-Party Notices & License Boundaries

本仓库原创代码采用 [MIT License](LICENSE) 开源，但**MIT 许可仅适用于本仓库原创编写的代码**，不覆盖也不替代以下第三方上游项目、参考实现、模型权重及数据集的原始许可协议。使用者在复现、分发或用于商业场景前，请务必遵守各上游组件自身的许可条款。

---

## 1. Meta `facebookresearch/SpinQuant`（受限非商业参考实现）

- **来源仓库**：<https://github.com/facebookresearch/SpinQuant>
- **锁定 Commit**：`8f47aa3f00e8662caf1a484153920a07e5281c3a`
- **原始许可证**：**Creative Commons Attribution-NonCommercial 4.0 International (CC BY-NC 4.0)**（非商业使用许可）
- **论文出处**：Zechun Liu, Changsheng Zhao, Igor Fedorov, Bilge Soran, Dhruv Choudhary, Raghuraman Krishnamoorthi, Vikas Chandra, Yuandong Tian, Tijmen Blankevoort, *SpinQuant: LLM Quantization with Learned Rotations*, ICLR 2025.
- **本仓库受影响范围**：
  1. **运行时直接导入官方模块的文件**（执行以下脚本或测试需额外克隆上游仓库，且受 CC BY-NC 4.0 约束）：
     - `scripts/run_stage_s2_train_pytorch_ref.py`
     - `scripts/run_stage_s3_ppl_benchmark.py`
     - `scripts/run_stage_s5b1_zeroshot_align.py`
     - `scripts/run_stage_s5b2_1b_zeroshot.py`
     - `scripts/run_stage_s5c_precheck.py`
     - `scripts/run_stage_s5d_3b_ppl_benchmark.py`
     - `tests/test_stage_s1a_fwht.py`
     - `tests/test_stage_s1b_rotation_equiv.py`
     - `tests/test_stage_s1c_quant.py`
     - `tests/test_stage_s1d_sgdg.py`
     - `tests/test_stage_s3ab_align.py`
     - `tests/diagnose_s3b_downproj.py`
     - `tests/test_stage_s3b3_full_calib_downproj.py`
     - `tests/test_stage_s5_hadamard_3072.py`
  2. **算法对照说明**：
     - `spinquant_jittor/` 目录下全部 19 个 Python 模块为独立编写的纯 Jittor 实现（零 PyTorch 依赖，不包含上游源码复制），但其数学流程与算法超参数遵循 SpinQuant 论文与上述官方参考实现的公开设计（如 Norm 融合、R1–R4 旋转位置、Cayley SGDG 固定点迭代与随机 QR 退缩、GPTQ 权重量化）。
     - 如计划将本仓库（含衍生实现或训练产物）用于商业用途，请自行评估上游 CC BY-NC 4.0 协议及学术算法相关的使用边界。

---

## 2. 外部模型权重与数据集（不随本仓库分发）

| 资产 | 来源 | 原始许可证 | 说明 |
| :--- | :--- | :--- | :--- |
| **Meta Llama-3.2-1B / 3B** | `meta-llama/Llama-3.2-1B`, `LLM-Research/Llama-3.2-1B`, `LLM-Research/Llama-3.2-3B` | **Llama 3.2 Community License Agreement** | 需由用户自行下载，不随本仓库分发 |
| **WikiText-2 (`wikitext-2-raw-v1`)** | Salesforce / HuggingFace `wikitext` | **CC BY-SA 3.0** | 需由用户自行下载并生成本地 `.npy` 缓存 |

---

## 3. 主要开源运行时依赖

| 组件 | 许可证 | 用途 |
| :--- | :--- | :--- |
| [Jittor](https://github.com/Jittor/jittor) | Apache-2.0 | 主计算与自动微分框架 |
| [NumPy](https://numpy.org/) | BSD-3-Clause | 权重加载、数据处理、CPU QR 退缩与指标计算 |
| [safetensors](https://github.com/huggingface/safetensors) | Apache-2.0 | 零 PyTorch 依赖权重读取 |
| [HuggingFace Transformers](https://github.com/huggingface/transformers) | Apache-2.0 | Tokenizer 加载及 PyTorch 参考对照模型 |
| [HuggingFace Datasets](https://github.com/huggingface/datasets) | Apache-2.0 | WikiText-2 原始文本加载 |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | 仅用于跨框架参考对照与单元测试（可选） |
| [Matplotlib](https://matplotlib.org/) | PSF-based License | 实验曲线与柱状图绘制 |
| [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) (`0.4.8`) | MIT | Stage S5-B 常识推理任务 prompt 构造与 `acc` / `acc_norm` 指标核算 |
