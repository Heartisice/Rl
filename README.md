# RL — 大模型强化学习与对齐（基础教学 & 工业级 A100 多领域训练评测套件）

本仓库同时提供**双尺度（Dual-Scale）**的大模型后训练实现：
1. **基础原理快速入门（`configs/default.yaml`）**：基于 `Qwen/Qwen2.5-0.5B-Instruct`（显存 `< 3.5 GB`，2 分钟跑完）或 `--synthetic-tiny`（本地 CPU 2 秒调试），直观理解 **DPO**、**PPO** 与 **GRPO** 核心公式。
2. **工业级纯底座（Pure Base）多领域后训练与前后对比套件（`configs/industrial_a100.yaml`）**：遵循 **DeepSeek-R1-Zero** 范式，直接从**未经任何指令微调/RLHF 的纯预训练底座**（`A100 / L4` 上运行 `Qwen/Qwen2.5-3B` Base，`T4` 15GB 自适应回退运行 `Qwen/Qwen2.5-1.5B` Base）出发，结合 **7 模块全线性层 LoRA** 与**零额外显存 Ref 切换**，在 **2,400 道多领域推理训练集（`1,200 GSM8K` + `600 Countdown` + `600 多步代数`）** 上开展长程训练，并在 **240 道未见测试集** 上进行**训练前（Step 0 零样本基线）vs 训练后（DPO / PPO / GRPO）定量 `Pass@1` 与同题推理过程并排对比**（完整实测结果见 [`docs/A100_INDUSTRIAL_REPORT.md`](docs/A100_INDUSTRIAL_REPORT.md)：严格 `Pass@1` 从训练前 **`7.50%`** 提升至 DPO **`50.42%`**、PPO **`46.25%`**、GRPO/DAPO **`57.08%`**）。

---

## 1. 三大算法工业级机制一览

| 算法 | 源码入口 | 工业级增强特性（`industrial_a100.yaml`） |
| :--- | :--- | :--- |
| **DPO + RPO-SFT** | `src/dpo.py` | 2,200 对真实思维链正负偏好对 + 200 对验证集、**cDPO 标签平滑**、**RPO 长度归一化 SFT 锚点损失**（防止长训对数概率坍缩）、分块序列 Logprobs、零显存 LoRA Ref 切换。 |
| **Curriculum PPO** | `src/ppo.py` | 3 阶段难度课程学习、**双层 MLP 浮点价值头（独立高学习率）**、**Critic 预热阶段（`critic_warmup_steps`）**、**PPO 裁剪价值损失**、**自适应 KL 控制器** 与 GAE 广义优势估计。 |
| **GRPO / DAPO** | `src/grpo.py` | 大组采样（$B=6, G=8 \rightarrow 48$ 条轨迹/步）、**`</answer>` 动态早停截断**、**DAPO 非对称裁剪（`[0.80, 1.28]`）**、**零方差废组动态过滤** 与全局有效 Token 归一化。 |

---

## 2. 目录结构

```text
RL/
├── configs/
│   ├── default.yaml              # 0.5B 快速入门配置（T4 / L4 / A100 通用）
│   ├── industrial_a100.yaml      # 纯 Base 模型三大算法 (DPO / PPO / GRPO) 长训与前后对比配置
│   ├── exp1_vanilla_grpo.yaml    # 消融实验 1：原始 Vanilla GRPO（对称裁剪 + 稀疏二值奖励对照）
│   ├── exp2_drgrpo_fast.yaml     # 消融实验 2：Dr.GRPO 无长度偏置损失 + 5-gram 复读早停采样加速
│   ├── exp3_dapo_dense.yaml      # 消融实验 3：DAPO 非对称裁剪 + 稠密过程/思维链格式奖励塑形
│   └── exp4_r1_twostage.yaml     # 消融实验 4：DeepSeek-R1 二阶段冷启动接力（80步 CoT DPO -> 120步在线 GRPO）
├── docs/
│   ├── A100_INDUSTRIAL_REPORT.md     # 第一轮实测报告：纯 Base 模型训练前 vs DPO vs PPO vs GRPO
│   └── MULTICARD_RESEARCH_REPORT.md  # 第二轮实测报告：4 组 GRPO 消融、复读早停 1.35x 加速与 <think> 涌现对比
├── notebooks/
│   └── colab_tutorial.ipynb      # Google Colab 交互式教程
├── scripts/
│   └── sync_swanlab.ps1          # 将回传的离线 swanlog 实验曲线一键同步至 SwanLab 云端
├── src/
│   ├── __init__.py
│   ├── common.py                 # 模型加载、分块 Logprobs、带 </answer> 早停的分批采样
│   ├── datasets_industrial.py    # R1-Zero Base 提示模板、GSM8K/Countdown/代数数据集与严格+宽松校验器
│   ├── evaluator.py              # 240 道未见测试集批量贪心 Pass@1 评估器（输出定量指标与同题定性样本）
│   ├── tracker.py                # 余弦退火预热调度、7 模块 LoRA 封装与 SwanLab (Cloud/Local) 追踪器
│   ├── dpo.py                    # DPO / RPO 训练器
│   ├── ppo.py                    # Curriculum PPO 训练器
│   ├── grpo.py                   # GRPO / DAPO 训练器
│   └── run_campaign.py           # 分阶段编排运行与训练前后对比报告自动生成器
├── colab_industrial_job.py       # Colab 可见终端托管长程训练入口（支持 A100 -> L4 -> T4 自适应）
├── .gitignore
├── GEMINI.md
├── README.md
└── requirements.txt
```

---

## 3. 快速运行

### 工业级 A100 完整基准训练与评测

```bash
pip install -r requirements.txt
python -m src.run_campaign --config configs/industrial_a100.yaml --stage all --swanlab
```

也可按阶段独立执行：`--stage base_eval`、`--stage dpo`、`--stage ppo`、`--stage grpo`、`--stage report`。

### 本地零下载 CPU 极速验证

```bash
python -m src.dpo  --config configs/default.yaml --synthetic-tiny --steps 4
python -m src.ppo  --config configs/default.yaml --synthetic-tiny --steps 3
python -m src.grpo --config configs/default.yaml --synthetic-tiny --steps 3
```
