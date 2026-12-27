# RL — 大模型强化学习与对齐（基础教学 & 工业级 A100 多领域训练评测套件）

本仓库同时提供**双尺度（Dual-Scale）**的大模型后训练实现：
1. **基础原理快速入门（`configs/default.yaml`）**：基于 `Qwen/Qwen2.5-0.5B-Instruct`（显存 `< 3.5 GB`，2 分钟跑完）或 `--synthetic-tiny`（本地 CPU 2 秒调试），直观理解 **DPO**、**PPO** 与 **GRPO** 核心公式。
2. **工业级 A100 多领域训练与评测套件（`configs/industrial_a100.yaml`）**：基于 **`Qwen/Qwen2.5-3B-Instruct` + 7 模块全线性层 LoRA（`r=32, alpha=64`）+ 零额外显存 Ref 切换**，在 **2,400 道多领域推理训练集（真实 `GSM8K` + `Countdown` + 多步代数方程）** 上开展长程训练，并在 **240 道未见测试集** 上定期评估 `Pass@1` 曲线并上报 SwanLab。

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
│   └── industrial_a100.yaml      # 3B 工业级 A100 多领域长训与评测配置
├── docs/
│   └── A100_INDUSTRIAL_REPORT.md # A100 实测多领域 Pass@1 对比实验报告（训练后自动编译生成）
├── notebooks/
│   └── colab_tutorial.ipynb      # Google Colab 交互式教程
├── src/
│   ├── __init__.py
│   ├── common.py                 # 模型加载、分块 Logprobs、带 </answer> 早停的分批采样
│   ├── datasets_industrial.py    # GSM8K + Countdown + 多步代数数据集构建与无 eval() 安全校验器
│   ├── evaluator.py              # 240 道多领域测试集批量贪心 Pass@1 评估器
│   ├── tracker.py                # 余弦退火预热调度、7 模块 LoRA 封装与 SwanLab (Cloud/Local) 追踪器
│   ├── dpo.py                    # DPO / RPO 训练器
│   ├── ppo.py                    # Curriculum PPO 训练器
│   ├── grpo.py                   # GRPO / DAPO 训练器
│   └── run_campaign.py           # 分阶段编排运行与对比实验报告自动生成器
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
