# RL — 大模型强化学习与对齐基础算法（DPO / PPO / GRPO）

从零用最直观的原生 PyTorch 实现大模型后训练（Post-Training）三大核心算法：**DPO**、**PPO** 与 **GRPO**。默认使用轻量级小模型 `Qwen/Qwen2.5-0.5B-Instruct`（显存占用 `< 3.5 GB`，免费版 Colab T4 或 Colab Pro L4/A100 均可在 1~2 分钟内跑完），同时支持 `--synthetic-tiny` 在本地 CPU 上 2 秒跑通单步断点调试。

---

## 1. 三大算法核心思想一眼对比

| 算法 | 源码文件 | 是否在线采样 (Rollout) | 需要哪些模型常驻显存？ | 优势 / 损失核心思想 |
| :--- | :--- | :---: | :--- | :--- |
| **DPO** | `src/dpo.py` | ❌ 离线偏好对 `(chosen, rejected)` | `Policy` + `Ref`（2个） | 把策略本身当隐式奖励模型 $r = \beta \log \frac{\pi_\theta}{\pi_{\text{ref}}}$，直接拉大好回答与差回答的概率比差值。 |
| **PPO** | `src/ppo.py` | ✅ 在线采样（每题 1 条） | `Actor` + `Critic (Value Head)` + `Ref`（+ Reward） | 每个 Token 位置给 KL 惩罚，句末给任务奖励，靠 **Critic 价值网络 + GAE 逆序递推** 估计每个词的优势 $A_t$。 |
| **GRPO** | `src/grpo.py` | ✅ 在线组采样（每题 $G$ 条） | `Policy` + `Ref`（**砍掉 Critic!**） | 同一道题并行采样 $G$ 条回答，直接用**同组平均分和标准差** $A_i = \frac{r_i - \mu_G}{\sigma_G + \epsilon}$ 替代 Critic 网络，省显存且更稳。 |

---

## 2. 目录结构

```text
RL/
├── configs/
│   └── default.yaml              # Qwen2.5-0.5B 及 DPO / PPO / GRPO 基础超参
├── notebooks/
│   └── colab_tutorial.ipynb      # Google Colab 一键拉取并依次运行三大算法对比教程
├── src/
│   ├── __init__.py
│   ├── common.py                 # 小模型加载、自回归 Logprobs 错位对齐、批量采样与内置算术/偏好小数据集
│   ├── dpo.py                    # DPO 从零实现（隐式奖励差值与偏好准确率追踪）
│   ├── ppo.py                    # RLHF-PPO 从零实现（ActorCritic 价值头、Token 级 KL 塑形、GAE 递推）
│   └── grpo.py                   # GRPO 从零实现（Group 采样、组内标准化优势、Schulman k3 KL）
├── .gitignore
├── GEMINI.md
├── README.md
└── requirements.txt
```

---

## 3. 快速运行

### 方式 A：Google Colab 运行真实 `Qwen2.5-0.5B-Instruct`
在 Colab 中打开 `notebooks/colab_tutorial.ipynb` 依次点击运行即可，或在终端执行：

```bash
pip install -r requirements.txt
python -m src.dpo  --config configs/default.yaml
python -m src.ppo  --config configs/default.yaml
python -m src.grpo --config configs/default.yaml
```

### 方式 B：本地 CPU 零下载 2 秒调试（无需 GPU、无需下载权重）

```bash
python -m src.dpo  --config configs/default.yaml --synthetic-tiny --steps 5
python -m src.ppo  --config configs/default.yaml --synthetic-tiny --steps 3
python -m src.grpo --config configs/default.yaml --synthetic-tiny --steps 3
```
