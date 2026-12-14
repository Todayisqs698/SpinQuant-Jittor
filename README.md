# SpinQuant-Jittor

使用 **Jittor（计图）** 框架复现 **SpinQuant**（*SpinQuant: LLM Quantization with Learned Rotations*, ICLR 2025），以 **LLaMA-3.2-1B** 为目标模型，并对照 Meta 官方 SpinQuant 算法与优化流程实现独立的 PyTorch 参考路径，用于跨框架数值、训练趋势与端到端量化评测验证。

- **纯 Jittor 主路径**：核心包 `spinquant_jittor/`（18 个文件）与主训练脚本 `scripts/run_stage_s2_train_jittor.py` 经 AST 检查确认零 `torch` 导入（`checked=19, leaks=[]`）；其中 `cayley_sgd.py` 的随机 QR 退缩在 CPU 侧调用 `numpy.linalg.qr`，跨框架对齐测试（`S0 / S1 / S2-A / S3`）与六组联合评测脚本则显式引入 PyTorch 与官方参考代码用于对照。
- **三层次对齐口径**：数值对齐（S0 FP32 前向与 S1 算子）、训练对齐（S2 100 步 Loss 趋势相关性 `r=0.9186`，非逐点一致）、端到端对齐（S3 测试 PPL：Jittor `17.9918` vs PyTorch 参考 `17.5028`，相对差距约 `2.79%`）。
- **实验边界**：当前 W4A4KV4 结果均为量化算法与伪量化推理模拟评测，未在真实 INT4 专用硬件上验证吞吐量或推理加速；结果用于同模型（LLaMA-3.2-1B）、同测试集（WikiText-2）下的不同方法对比，不与原论文 7B/8B 模型及零样本推理表格做直接数值比较。

---

## 目录结构

```text
SpinQuant-Jittor/
├── spinquant_jittor/           # 纯 Jittor 核心包（FWHT / Norm融合 / STE量化 / Cayley SGDG / GPTQ / LLaMA-3.2 底座）
├── scripts/                    # S0 准入、S2 双框架旋转优化、S3 六组 PPL 评测与绘图脚本
├── tests/                      # S1 算子、S2-A 预检、S3-A/B/B3 对齐与诊断脚本
├── outputs/
│   ├── figures/                # 训练曲线与 PPL 对比图
│   └── logs/                   # S0–S3 实测日志、100 步 CSV、评测 JSON 与完整 data_manifest.json
├── requirements-jittor.txt     # 纯 Jittor 主路径依赖（不含 PyTorch）
├── requirements-reference.txt  # PyTorch 参考对照额外依赖（CUDA 12.1 wheel 源）
└── requirements-lock.txt       # 统一实测锁定环境清单（含对照依赖）
```

---

## 环境配置

实测环境：AutoDL 云服务器，**RTX 4090 D (24 GB)** / 16 核 Xeon / 80 GB RAM / Ubuntu / CUDA 12.1 / Python 3.12。

```bash
# 1. 仅运行纯 Jittor 主训练路径与绘图
pip install -r requirements-jittor.txt

# 2. 如需运行跨框架对齐测试（S0 / S1 / S2-A / S3）与 PyTorch 参考对照
pip install -r requirements-reference.txt
git clone https://github.com/facebookresearch/SpinQuant /path/to/official_SpinQuant
git -C /path/to/official_SpinQuant checkout 8f47aa3f00e8662caf1a484153920a07e5281c3a

# 3. 路径与环境变量配置（所有脚本均支持通过环境变量覆盖默认路径）
export SPINQUANT_MODEL_DIR=/path/to/Llama-3.2-1B
export SPINQUANT_OFFICIAL_ROOT=/path/to/official_SpinQuant
export LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6
export HF_ENDPOINT=https://hf-mirror.com
```

---

## 运行前：实验资产获取与恢复

大体积模型权重、数据缓存与 `.npz` 旋转矩阵不随 Git 仓库提交，完整 64 位 SHA256 清单见 [`outputs/logs/data_manifest.json`](outputs/logs/data_manifest.json)。支持以下两种复现模式：

- **完整复现模式（从零运行）**：下载 `LLaMA-3.2-1B` 后按顺序执行 `S0 → S2 → S3`，脚本会自动构造全部 WikiText-2 缓存并生成旋转矩阵。
- **结果复现模式（直接评测）**：下载 `LLaMA-3.2-1B` 与归档的 3 份旋转矩阵 `.npz`，核验 `sha256sum` 后直接运行 `S3-C` 评测脚本。

| 实验资产 | 目标路径 | 获取或生成方式 | SHA256 前缀（完整值见清单） |
| --- | --- | --- | --- |
| **LLaMA-3.2-1B 权重** | `/root/autodl-tmp/models/Llama-3.2-1B/` | 从 ModelScope (`LLM-Research/Llama-3.2-1B`) 或 HuggingFace 下载 | `68a2e4be76fa7094...` |
| **WikiText-2 完整测试集** | `data/wikitext2_test_full_llama32_ids.npy` | 运行 `run_stage_s0_admission.py` 自动从 `Salesforce/wikitext` 构造 | `8db52ad394c9e7b7...` |
| **WikiText-2 2048 分块训练集** | `data/wikitext2_train_blocks_2048_llama32.npy` | 运行 `run_stage_s2_train_jittor.py` 自动构造 | `d87c34f3f61a62e9...` |
| **GPTQ 128×2048 校准集** | `data/wikitext2_gptq_calib_128x2048_llama32.npy` | 运行 `tests/test_stage_s3ab_align.py` 自动切分前 128 块 | `55e2152ea1048083...` |
| **初始随机 Hadamard 旋转矩阵** | `outputs/checkpoints/stage_s2_init_spinq_had_R.npz` | 运行 `run_stage_s2_train_jittor.py` (`--seed 42`) 自动生成 | `0dd214262222a5c9...` |
| **Jittor 100 步学习旋转矩阵** | `outputs/checkpoints/stage_s2_jittor_spinq_had_R.npz` | 运行 `run_stage_s2_train_jittor.py` 生成 | `f5a03332cf3633c8...` |
| **PyTorch 参考学习旋转矩阵** | `outputs/checkpoints/stage_s2_pytorch_ref_spinq_had_R.npz` | 运行 `run_stage_s2_train_pytorch_ref.py` 生成 | `8d26fc224e48b401...` |

---

## 运行命令

### 1. 纯 Jittor 主路径（仅需 `requirements-jittor.txt`）
配置：`W16A4KV4`、BF16 冻结基座 + 17 个 FP32 可训练旋转矩阵（$R_1$ + 16 层 $R_2$）、显式逐层梯度检查点、`micro_batch=1, grad_accum=8`、`lr=1.5` cosine 衰减、`SGDG (momentum=0)`。

```bash
# 纯 Jittor 100 步旋转优化（自动构造训练集缓存并导出 stage_s2_init_spinq_had_R.npz）
python scripts/run_stage_s2_train_jittor.py --model-dir "$SPINQUANT_MODEL_DIR" \
  --max-steps 100 --grad-accum 8 --lr 1.5 --seed 42 --tag spinq_had

# 基于已归档日志重新绘制对比图
python scripts/plot_stage_s2_curves.py
python scripts/plot_stage_s3_ppl.py
```

### 2. 跨框架对齐验证与完整六组评测（需 `requirements-reference.txt` + `official_SpinQuant`）
```bash
# S0 准入、S1 四大算子对齐与 S2-A 检查点预检
python scripts/run_stage_s0_admission.py --model-dir "$SPINQUANT_MODEL_DIR" --official-repo "$SPINQUANT_OFFICIAL_ROOT"
python tests/test_stage_s1a_fwht.py
python tests/test_stage_s1b_rotation_equiv.py
python tests/test_stage_s1c_quant.py
python tests/test_stage_s1d_sgdg.py
python tests/test_stage_s2a_precheck.py

# PyTorch 参考实现 100 步对照（加载同一初始旋转矩阵与同一分块序列）
python scripts/run_stage_s2_train_pytorch_ref.py --model-dir "$SPINQUANT_MODEL_DIR" \
  --max-steps 100 --grad-accum 8 --lr 1.5 --seed 42 --tag spinq_had \
  --init-ckpt outputs/checkpoints/stage_s2_init_spinq_had_R.npz

# S3 GPTQ 对齐、满秩诊断与六组全量 PPL 评测（结果复现模式可附加 --strict-ckpt-hash）
python tests/test_stage_s3ab_align.py
python tests/test_stage_s3b3_full_calib_downproj.py
python scripts/run_stage_s3_ppl_benchmark.py --model-dir "$SPINQUANT_MODEL_DIR"
```

---

## 结果 Log

### 1. 数值与算子对齐（Stage S0 / S1 / S3-B3）

| 阶段 | 验证项 | 关键实测指标 | 日志文件 |
| --- | --- | --- | --- |
| **S0** | FP32 整网前向与 WikiText-2 Test PPL | Logits `RelErr=2.03e-06` (`Top-1=100%`)；PPL `12.9598` (JT) vs `12.9599` (PT) | `outputs/logs/stage_s0_admission.log` |
| **S1-A** | 纯 Jittor GPU FWHT (`64/2048/8192`) | 前向 `RelErr=0.000e+00`，`(1, 2048, 8192)` 前向+反向 `15.63 ms` | `outputs/logs/stage_s1a_fwht.log` |
| **S1-B** | Norm 融合与 `R1/R2/R3/R4` 旋转等价性 | 动态/离线折叠 `RelErr=1.99e-06` (`<1e-5`)，转置对齐 `4.23e-07~8.12e-07` | `outputs/logs/stage_s1b_rotation_equiv.log` |
| **S1-C** | W16A4KV4 STE 量化器（含 BF16） | FP32 `3.70e-08~6.71e-08`，BF16 `0.000e+00`，STE 梯度对齐误差（MaxAbs）`0.000e+00` | `outputs/logs/stage_s1c_quant.log` |
| **S1-D** | Stiefel `SGDG` + 随机 QR 退缩 | 单步/五步/强制命中 QR 相对误差 `1.27e-07~1.80e-06` | `outputs/logs/stage_s1d_sgdg.log` |
| **S3-B3** | `L0.down_proj (8192)` 完整 `128×2048` GPTQ | Full `H` `RelErr=2.86e-07`；**GPTQ 整数匹配 `98.1299%`**（补偿前 RTN `100%`）；测试集重构目标 `PT=0.044525`, `JT=0.044566`；层输出 `CosSim=0.999819` | `outputs/logs/stage_s3b3_full_calib_downproj.log` |

### 2. 100 步旋转优化训练对比（Stage S2）

| 框架 | 前 10 步 → 后 10 步均值 Loss | 最低 Loss | 最终 `R1 / R2_max` 正交误差 | 总耗时 | 峰值显存 |
| --- | --- | --- | --- | --- | --- |
| **Jittor (`SpinQ_had`)** | `2.5751 → 2.5029` (`-2.80%`) | `2.1741` (Step 46) | `1.56e-05 / 3.32e-06` | `15.06 min` | `9197 MiB` |
| **PyTorch 参考实现** | `2.5776 → 2.4758` (`-3.95%`) | `2.2059` (Step 46) | `2.77e-05 / 5.08e-06` | `16.35 min` | `7691 MiB` |

> 100 步 Loss 曲线 Pearson 相关性 `r = 0.9186`（`mean |ΔLoss| = 0.02701`），两框架优化趋势基本一致，但轨迹并非逐点相同；Step 65 命中 QR 退缩将 Jittor `R1` 正交误差从 `1.81e-05` 压回 `2.21e-06`。完整逐 step 数据见 `outputs/logs/stage_s2_100steps_align.csv`。

![Stage S2 旋转优化训练曲线](outputs/figures/stage_s2_rotation_opt_curves.png)

### 3. 全量 WikiText-2 Test PPL 六组对照（Stage S3-C，`valid_tokens=288,511`）

| 方法 | 权重 | 激活/KV | 旋转配置 | WikiText-2 PPL (↓) | Avg NLL | 量化 / 评测耗时 |
| --- | --- | --- | --- | --- | --- | --- |
| **FP32 Baseline (S0)** | FP32 | FP32 | 无 | **12.9598** | 2.561849 | — / 35.3s |
| **RTN（无旋转）** | W4 | A4/KV4 | 无 | **506.8791** | 6.228273 | 8.0s / 52.2s |
| **GPTQ（无旋转）** | W4 | A4/KV4 | 无 | **361.4194** | 5.890039 | 494.4s / 42.0s |
| **Random SpinQuant + GPTQ** | W4 | A4/KV4 | 未训练 `R1/R2` + `R3/R4` | **19.7905** | 2.985204 | 513.2s / 55.1s |
| **Jittor SpinQuant + GPTQ** | W4 | A4/KV4 | Jittor 学习 `R1/R2` + `R3/R4` | **17.9918** | 2.889918 | 507.9s / 55.2s |
| **PyTorch SpinQuant + GPTQ** | W4 | A4/KV4 | PyTorch 参考学习 `R1/R2` + `R3/R4` | **17.5028** | 2.862362 | 229.4s / 46.5s |

![Stage S3-C W4A4KV4 PPL 六组对照](outputs/figures/stage_s3_w4a4kv4_ppl_comparison.png)

实验结果呈现三个清晰层次：
1. **旋转对低比特量化至关重要**：无旋转 GPTQ 的 PPL 仍高达 `361.4194`，引入未训练的随机 Hadamard 旋转（Random SpinQuant）后即大幅降至 `19.7905`（降幅 `94.5%`）。
2. **学习旋转带来进一步收益**：在相同 `R3/R4`、相同 `128×2048` GPTQ 校准集与统一 `512/512` 评测协议下，纯 Jittor 经 Cayley SGDG 学习得到的 `R1/R2` 将 PPL 从 `19.7905` 进一步降至 **`17.9918`**（相对改善约 **`9.09%`**）。
3. **跨框架对齐良好但仍有数值差异**：Jittor 与 PyTorch 参考实现的最终测试 NLL 相差 `0.0276`，端到端 PPL 相对差距约 `2.79%`，距离 FP32 基线（`12.9598`）仍有 `5.03` PPL 差距。完整 JSON 见 `outputs/logs/stage_s3c_ppl_benchmark.json`。

### 4. Stage S5-A：`LLaMA-3.2-1B` 核心消融矩阵（纯 Jittor，WikiText-2 Test `288,511` tokens）

| 消融项 | 配置 | 旋转与 Hadamard 策略 | 权重量化 | PPL (↓) | Avg NLL | 完整记录 |
| --- | --- | --- | --- | --- | --- | --- |
| **S5-A1（`2×2` 拆解）** | `W4A4KV4` | Jittor 学习 `R1/R2` + `R3/R4` | **RTN** | **30.5892** | 3.420646 | `outputs/logs/stage_s5_a/rtn/` |
| **S5-A2（`R3/R4` 开关）** | `W4A4KV4` | 固定同一份 `R1/R2`，**关闭 `R3/R4`** | GPTQ | **216.4092** | 5.377171 | `outputs/logs/stage_s5_a/no_had_fixed/` |
| **S5-A3a（跨位宽迁移）** | `W4A8KV8` | 复用 `W16A4KV4` 学习旋转 + `R3/R4` | GPTQ | **14.1733** | 2.651361 | `outputs/logs/stage_s5_a/multi_bit/w4a8kv8/` |
| **S5-A3b（跨位宽迁移）** | `W4A4KV16` | 复用 `W16A4KV4` 学习旋转 + `R3/R4` | GPTQ | **16.9744** | 2.831707 | `outputs/logs/stage_s5_a/multi_bit/w4a4kv16/` |

![Stage S5-A 核心消融结果](outputs/figures/stage_s5_1b_ablations.png)

### 5. Stage S5-B：4 项全量 Zero-shot 常识推理评测（`lm-eval==0.4.8`，`6,653` 题 / `20,398` 请求）

在 S5-B1 分层 64 题逐候选对齐（Token 数一致率 `100%`、最终预测一致率 `64/64`、官方 7 项指标 `exact_match=true`、`batch=16` 最大 log-likelihood 绝对误差 `2.785e-04`）通过后，完成 S5-B2 五组全量评测：

| 模型配置 | `ARC-Easy` (`acc_norm`) | `ARC-Challenge` (`acc_norm`) | `PIQA` (`acc_norm`) | `WinoGrande` (`acc`) | **主指标宏平均** | `macro_acc` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **FP32 基线** | `60.48%` | `36.26%` | `74.59%` | `60.69%` | **58.01%** | `58.00%` |
| **GPTQ（无旋转 W4A4KV4）** | `30.77%` | `23.21%` | `53.75%` | `48.46%` | **39.05%** | `38.52%` |
| **Random SpinQuant + GPTQ** | `51.18%` | `29.78%` | `66.27%` | `55.17%` | **50.60%** | `50.51%` |
| **Jittor SpinQuant + GPTQ** | `50.59%` | **32.08%** | **68.17%** | **56.51%** | **51.84%** | `51.79%` |
| **PyTorch SpinQuant + GPTQ** | `52.61%` | `33.36%` | `68.06%` | `55.80%` | **52.46%** | `52.50%` |

> Jittor SpinQuant 相比 Random SpinQuant 宏平均净增 **`+1.24` 个百分点**；与独立 PyTorch SpinQuant 宏平均仅差 **`0.62` 个百分点**（相对差距 `1.18%`）。完整分组 JSON 见 `outputs/logs/stage_s5_b2/summary.json`。

![Stage S5-B2 四项全量 Zero-shot 评测](outputs/figures/stage_s5_1b_zeroshot.png)

### 6. Stage S5-C/D：`LLaMA-3.2-3B` 双模型扩展验证（单卡 RTX 4090 D 24 GB）

针对 `LLaMA-3.2-3B`（28 层，`hidden=3072 = 12×256`，`intermediate=8192`，`head_dim=128`，双分片权重），在完成结构化 `Hadamard-3072` 三层一致性验证（`||H^T H - I||_F = 3.31e-13`，官方 `random_hadamard_matrix(3072)` `RelErr = 1.80e-08`，前向/反传 `≤ 1.38e-07`）与 Gate C1–C3 预检（FP32 前向 `CosSim=1.0`，`RelErr=1.79e-06`，FP32 PPL `10.261372` vs `10.261397`）后，完成双框架 100 步训练与五组 W4A4KV4 WikiText-2 Test PPL 对照：

- **Stage S5-C（3B 100 步 `W16A4KV4` 旋转训练对齐）**：
  - 100 步 Loss 曲线 **Pearson `r = 0.99726`**（`mean |ΔLoss| = 0.00656`），两端同步在 Step 46 触底；
  - 前 10 步 → 后 10 步均值：Jittor `2.2446 → 2.1475 (-4.33%)` vs PyTorch 参考 `2.2469 → 2.1499 (-4.32%)`；
  - 耗时与显存：Jittor `37.85 min`（`nvidia-smi` 采样峰值 `16,939 MiB`）vs PyTorch 参考 `38.73 min`（`max_memory_allocated = 12,044 MiB`）；最终 `R1/R2_max` 正交误差分别为 `2.57e-05 / 4.11e-06`（Jittor）与 `5.02e-05 / 7.69e-06`（PyTorch）。完整汇总见 `outputs/logs/stage_s5_c/c4_c5_summary.json`。

- **Stage S5-D（3B 五组 W4A4KV4 WikiText-2 Test PPL，`valid_tokens = 288,511`）**：

| 组别 | 模型配置（`LLaMA-3.2-3B`） | WikiText-2 PPL (↓) | Avg NLL | 量化 / 评测耗时 | 显存峰值（口径） |
| --- | --- | --- | --- | --- | --- |
| **D1** | **FP32 Baseline (Jittor)** | **10.2614** | 2.328386 | 0s / 71.1s | `14,767 MiB` (`nvidia-smi`) |
| **D2** | **GPTQ（无旋转 W4A4KV4）** | **154.0028** | 5.036971 | 1,131.8s / 105.0s | `15,333 MiB` (`nvidia-smi`) |
| **D3** | **Random SpinQuant + GPTQ** | **13.3939** | 2.594801 | 1,205.9s / 120.9s | `17,175 MiB` (`nvidia-smi`) |
| **D4** | **Jittor SpinQuant + GPTQ** | **11.7508** | 2.463920 | 1,165.2s / 121.6s | `17,175 MiB` (`nvidia-smi`) |
| **D5** | **PyTorch SpinQuant + GPTQ** | **11.7306** | 2.462202 | 584.0s / 99.9s | `14,708.6 MiB` (`max_alloc`) |

> 3B 上学习旋转相对随机旋转进一步降低 **`12.27%`** PPL（`13.3939 → 11.7508`），Jittor 与 PyTorch 最终端到端 PPL 相对差距收窄至 **`+0.172%`**（绝对差仅 `0.0202`），距 FP32 基线仅 `+1.49` PPL。完整 JSON 见 `outputs/logs/stage_s5_d/llama32_3b/ppl/summary.json`。

![Stage S5-D LLaMA-3.2-3B W4A4KV4 PPL 对比](outputs/figures/stage_s5_3b_ppl_comparison.png)

---

## 局限性与工程说明

1. **伪量化模拟边界**：当前 W4A4KV4 评测基于伪量化算子模拟，未集成真实 INT4 TensorCore GEMM 硬件加速核函数。
2. **性能差距**：纯 Jittor 100 步旋转训练耗时与 PyTorch 参考实现接近（`15.06 min` vs `16.35 min`），但 16 层 GPTQ 离线校准耗时（`507.9s`）约为 PyTorch 参考（`229.4s`）的 `2.21` 倍，后续可通过 GPU Cholesky 算子与算子融合进一步优化。
3. **底层适配**：Jittor 1.3.11 在 `sm_89` 上 `cublasGemmEx` 不支持 FP64 矩阵乘，动态旋转矩阵乘采用 GPU FP32 计算（Norm 融合与去均值保持 FP64）。
4. **历史日志记录边界**：已归档的 `outputs/logs/stage_s3c_ppl_benchmark.json` 完整记录了六组 PPL、NLL 与耗时，但历史实验当时未采集每组峰值显存（新版评测脚本已补齐 Jittor 组 `nvidia-smi` 显存采样、PyTorch 组 `torch.cuda.max_memory_allocated` 采样、组内 `status` 字段及 fail-closed 资产哈希校验，未对历史实验 JSON 做任何事后修改）。

---

## 参考与许可

- **本项目许可与第三方边界**：本仓库原创代码采用 [MIT License](LICENSE) 开源；该许可**不覆盖**上游受限组件（Meta 官方 `facebookresearch/SpinQuant` 锁定 commit 的原始许可为 **CC BY-NC 4.0**，Llama-3.2-1B 受 **Llama 3.2 Community License** 约束，WikiText-2 受 **CC BY-SA 3.0** 约束）。完整来源、许可边界与受影响文件清单见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。
- **SpinQuant 论文**：Zechun Liu et al., *SpinQuant: LLM Quantization with Learned Rotations*, **ICLR 2025**. ([ICLR 2025 论文链接](https://proceedings.iclr.cc/paper_files/paper/2025/hash/e5b1c0d4866f72393c522c8a00eed4eb-Abstract-Conference.html))
- **Meta 官方实现**：[facebookresearch/SpinQuant @ 8f47aa3f](https://github.com/facebookresearch/SpinQuant/tree/8f47aa3f00e8662caf1a484153920a07e5281c3a)（**CC BY-NC 4.0**）
- **Jittor 框架**：[Jittor/jittor](https://github.com/Jittor/jittor)
