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
│   ├── default.yaml                  # 0.5B 快速入门配置（T4 / L4 / A100 / H100 通用）
│   ├── industrial_a100.yaml          # 第 1 轮：纯 Base 模型三大算法 (DPO / PPO / GRPO) 前后对比配置
│   ├── exp1_vanilla_grpo.yaml        # 第 2 轮消融 1：Vanilla GRPO 对照组
│   ├── exp2_drgrpo_fast.yaml         # 第 2 轮消融 2：Dr.GRPO 无长度偏置 + 5-gram 复读早停 (1.35x 提速)
│   ├── exp3_dapo_dense.yaml          # 第 2 轮消融 3：DAPO 非对称裁剪 + 稠密过程奖励
│   ├── exp4_r1_twostage.yaml         # 第 2 轮消融 4：DeepSeek-R1 二阶段冷启动接力
│   ├── w1_exp5_antihack_drgrpo.yaml  # 第 3 轮 Wave 1A：四重防伪反作弊 CoT + Dr.GRPO + Clip-Higher + G=8
│   ├── w1_exp6_lossless_r1_dual.yaml # 第 3 轮 Wave 1B：无损双 LoRA 二阶段 R1 (0% BF16 合并损耗)
│   ├── w1_exp7_entropy_tree_grpo.yaml# 第 3 轮 Wave 1C：高熵 KV 分叉树采样 (Peak-Entropy Tree Rollout)
│   ├── w2_exp8_scale_0p5b_base.yaml  # 第 3 轮 Wave 2A：Pure-Base Scaling Law (0.5B Base)
│   ├── w2_exp9_scale_3b_base.yaml    # 第 3 轮 Wave 2B：Pure-Base Scaling Law (3B Base + Fused Triton)
│   ├── w3_exp10_infra_bench.yaml     # 第 3 轮 Wave 3A：RL x LLM Infra 算子与 Rollout 系统基准测试
│   ├── w3_exp11_flagship_champion.yaml# 第 3 轮 Wave 3B：硬件自适应旗舰冲榜 (7B Base / 3B 无损双 LoRA R1)
│   └── w4_exp12_long_horizon_300.yaml# 第 3 轮 Wave 4 ：300 步长程在线 RLVR 收敛动力学研究
├── docs/
│   ├── COMPREHENSIVE_EXPERIMENT_REPORT.md # 【总报告】跨三轮完整学术实验分析、图表解读与顶会创新点提炼
│   ├── SHANGHAI_TRIP_DAILY_LOG.md         # 【实时成绩单】4 天全自动 8 波次云端实验实时日志与 SwanLab 链接
│   ├── BEGINNER_CODE_GUIDE_RL.md          # 【小白精讲 1】零基础逐行读懂 DPO / PPO / GRPO / 反作弊 / 双 LoRA
│   ├── BEGINNER_CODE_GUIDE_INFRA.md       # 【小白精讲 2】零基础逐行读懂 KV Cache / FlashAttention / PagedAttention / Triton / 高熵树采样
│   ├── A100_INDUSTRIAL_REPORT.md          # 第一轮实测报告：纯 Base 训练前 vs DPO vs PPO vs GRPO
│   ├── MULTICARD_RESEARCH_REPORT.md       # 第二轮实测报告：4 组 GRPO 消融、1.35x 提速与奖励黑客取证
│   └── figures/                           # 300-DPI PNG 与矢量 PDF 科研图表（每次新波次完成自动刷新）
├── paper/
│   ├── main.tex                      # 双栏 NeurIPS / ICML / MLSys 风格 LaTeX 学术论文手稿
│   └── figures/                      # 论文矢量插图
├── notebooks/
│   └── colab_tutorial.ipynb          # Google Colab 交互式教程
├── scripts/
│   ├── run_4day_campaign.ps1         # 4 天 8 波次全自动抢卡 (H100->A100->L4->T4)、续训、回传与推送总控
│   ├── sync_and_log_experiment.py    # 自动同步 SwanLab 云端看板并更新 SHANGHAI_TRIP_DAILY_LOG.md
│   └── plot_all_experiments.py       # 自动汇总全轮次 JSON 曲线渲染高分辨率科研图表
├── src/
│   ├── __init__.py
│   ├── fused_ops.py                  # Triton 在线 Softmax 分块词表对数概率与原地反向梯度 + 融合 GRPO Loss
│   ├── infra_rollout.py              # 前缀 KV 广播活跃行压缩 + 香农熵峰值 KV 分叉树采样 (Tree Rollout)
│   ├── benchmark_infra.py            # RL x LLM Infra 算子显存与 Rollout 吞吐端到端基准测试器
│   ├── common.py                     # 模型加载、多后端 Logprobs、带 </answer> 与 5-gram 早停的分批采样
│   ├── datasets_industrial.py        # GSM8K / 3->4 数字 Countdown / 代数数据集与四重防伪反作弊校验器
│   ├── evaluator.py                  # 240 道盲测集贪心 Pass@1 + 真实无作弊 CoT 率评估器
│   ├── tracker.py                    # 无损双 LoRA 接力封装、5-gram 死循环检测与 SwanLab 追踪器
│   ├── dpo.py                        # DPO + RPO-SFT 训练器
│   ├── ppo.py                        # Curriculum PPO 训练器
│   ├── grpo.py                       # GRPO / Dr.GRPO / DAPO 训练器
│   └── run_campaign.py               # 分阶段编排运行与训练前后对比报告生成器
├── colab_4day_job.py                 # 4 天全自动硬件自适应云端训练入口 (H100 / A100 / L4 / T4)
├── colab_multicard_job.py            # 多卡消融托管入口
├── colab_industrial_job.py           # 第一轮基准托管入口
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
