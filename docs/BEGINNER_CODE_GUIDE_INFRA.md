# 给零基础小白的 LLM 推理与 RL 系统加速（Infra）代码逐行精讲指南

> **为什么做大模型强化学习（RL），最后拼的都是 Infra（底层系统加速）？**
> 在我们的实验里你已经亲眼看到了：在线强化学习（比如 GRPO）每训练 1 步，都要先让大模型在考场上现场写几十篇几百词的解题作文（这一步叫 **Rollout 采样**，占了整步时间的 **70%~85%**！），然后再把这些长句子塞回大模型算概率和梯度（这一步极容易**撑爆显存 OOM**！）。
> 这份指南用**零门槛的大白话 + 厨房比喻 + 带数字的矩阵形状**，带你把我们在 [Infra](file:///e:/InfraProject/Infra)、[RL/src/fused_ops.py](file:///e:/InfraProject/RL/src/fused_ops.py)、[RL/src/infra_rollout.py](file:///e:/InfraProject/RL/src/infra_rollout.py)、[efficient-rl-infra](file:///e:/InfraProject/efficient-rl-infra) 和 [rl-rollout](file:///e:/InfraProject/rl-rollout) 里亲手实现的 **6 大工业级 Infra 核心技术** 彻底搞懂！

---

## 一、 先懂 GPU 显卡的脾气：为什么算力那么猛，还是又慢又爆显存？

很多人以为 GPU 慢是因为“数学乘法算不过来”。**错！90% 的时候，GPU 的计算核心都在干瞪眼等数据搬运！**

把一张 A100 / T4 显卡想象成一家大餐厅的后厨：
1. **计算核心（Tensor Cores / CUDA Cores）= 切菜炒菜速度飞快的大厨**（每秒能炒几百万亿次乘法）。
2. **片上缓存（`SRAM` / Shared Memory）= 大厨手边的砧板**：
   - 速度**快到飞起**（~19 TB/s），但面积**小得可怜**（只有几十 MB，连半个模型都放不下）。
3. **显存（`HBM` / VRAM，比如 T4 的 15GB、A100 的 40/80GB）= 走廊尽头的大冷库**：
   - 容量很大（几十 GB），但从冷库把菜搬到砧板上的走廊很窄（带宽比砧板慢 **10 倍以上**！）。

这就是著名的 **Memory Wall（内存墙）**：
> **凡是笨办法**：每算完一个小步骤（比如算完矩阵乘法），就把巨大的中间半成品推回走廊尽头的大冷库（HBM），下一步再从冷库搬回来算 `Softmax` —— 显存瞬间塞满，大厨 90% 的时间都在等搬菜工！
> **凡是顶尖 Infra 高手（FlashAttention、Triton 融合算子）**：把菜切成一小块一小块（**Tiling 分块**）端上砧板（SRAM），**在砧板上一次性把乘法、取最大值、指数求和、挑目标词全套炒完**，最后只把一盘成品端回冷库！

记住这个“砧板 vs 冷库”的画面，下面 6 大技术你会一路秒懂！

---

## 二、 第一层基石：`KV Cache`（键值缓存）—— 消灭自回归接龙的重复劳动

对应代码：[Infra/src/kv_cache_basics.py](file:///e:/InfraProject/Infra/src/kv_cache_basics.py)

### 1. 没有 `KV Cache` 时大模型有多蠢？
大模型写回答是一个词一个词“接龙”的：
- 生成第 1 个词：把 `"12 + 15 ="`（4 个词）喂进去，算出 4 个词的 `Q, K, V`；
- 生成第 2 个词：把 `"12 + 15 = 2"`（5 个词）**从头再喂一遍**，前 4 个词的 `K, V` 又重算了一遍！
- 生成第 256 个词：前 255 个词被反反复复重算了 255 遍！总计算量是平方级 **$O(T^2)$**！

### 2. 为什么过去的 `K` 和 `V` 永远不会变？
打开 [kv_cache_basics.py](file:///e:/InfraProject/Infra/src/kv_cache_basics.py#L71-L103) 的 `forward_with_kv_cache`：
因为大模型有 **因果掩码（Causal Mask，不准偷看未来的词）**！第 3 个词在算自己的特征和 `Key / Value` 时，只能看到第 1、2、3 个词，根本看不到第 4~256 个词。所以**不管后面接了多少新词，前面已经生成的词的 `K` 和 `V` 向量连小数点后第 10 位都不会变！**

于是代码分成了两个截然不同的阶段：
1. **Prefill（预填充阶段，`kv_cache is None`）**：
   一口气把整道题目 `[B, P, D]` 喂进去，算出题目的 `(k_new, v_new)` 并存进 `kv_cache`。
2. **Decode（逐词解码阶段，`kv_cache is not None`）**：
   每次**只喂最新的 1 个词** `x_step`（形状 `[B, 1, D]`！），只算这 1 个词的 `q_new, k_new, v_new`，然后用两行 `torch.cat` 拼到历史账本后面：
   ```python
   k_all = torch.cat([k_past, k_new], dim=2)  # [B, H, T_past + 1, D_head]
   v_all = torch.cat([v_past, v_new], dim=2)
   scores = (q_new @ k_all.transpose(-2, -1)) / math.sqrt(self.head_dim)  # 仅仅 [1 x T] 而不是 [T x T]!
   ```
   **没有任何近似和精度损失（`verify_from_scratch_kv_equivalence` 实测误差 `< 1e-6`），解码复杂度直接从 $O(T^2)$ 降为线性 $O(T)$！**

### 3. 面试必考公式：怎么手算 KV Cache 占多少 MB 显存？什么是 GQA？
看 [kv_cache_basics.py](file:///e:/InfraProject/Infra/src/kv_cache_basics.py#L180-L194) 的 `compute_kv_cache_vram_formula`：
$$\text{KV 显存字节数} = 2 \text{ (K和V)} \times L \text{ (层数)} \times B \text{ (并发句子数)} \times H_{kv} \text{ (KV头数)} \times T \text{ (总长度)} \times d_h \text{ (每头维度)} \times \text{数据类型字节数}$$

为什么 `Qwen2.5-1.5B` 特别省 KV 显存？因为它用了 **GQA（Grouped-Query Attention，分组查询注意力）**：
- 它有 `12` 个查询头（`num_attention_heads = 12`），但让每 6 个查询头**共用 1 个 KV 头**（`num_key_value_heads = 2`）！
- 所以 $H_{kv}$ 直接缩小了 **6 倍**，同样显存能同时并行多做 6 倍的数学题！

---

## 三、 第二层基石：`FlashAttention-2` 与 `Online Softmax` —— 不存大矩阵怎么算精确注意力？

对应代码：[Infra/src/flash_attention_basics.py](file:///e:/InfraProject/Infra/src/flash_attention_basics.py)

### 1. 标准 Attention 死在哪里？
看第 34 行的 `naive_standard_attention`：当序列长度 $N = 8192$ 时，`scores = Q @ K^T` 会生成一个 `[B, H, 8192, 8192]` 的大矩阵。光是把这张大表写进显存冷库（HBM）再读出来算 `softmax`，显存直接爆掉！

### 2. 小白也能听懂的 `Online Softmax` 魔法
普通 `Softmax` 为什么要扫两遍整行数据？
因为公式 $\text{softmax}(s_j) = \frac{e^{s_j - m}}{\sum_k e^{s_k - m}}$ 需要先知道**整行的最大值 $m$**（减去最大值防止 $e^{100}$ 溢出成 `inf`），第二遍才能求和。如果不把整行 `[8192]` 算出来存着，我怎么知道整行最大值是多少？

看 [flash_attention_basics.py](file:///e:/InfraProject/Infra/src/flash_attention_basics.py#L97-L106) 里的 **5 行救世代码**：

```python
tile_max = s_ij.max(dim=-1, keepdim=True).values
m_new    = torch.maximum(m_i, tile_max)        # 1. 更新目前为止见过的最高分
alpha    = torch.exp(m_i - m_new)              # 2. 旧最高分和新最高分之间的修正系数！
p_tilde  = torch.exp(s_ij - m_new)             # 3. 当前小块的指数值

l_i = alpha * l_i + p_tilde.sum(dim=-1, keepdim=True)  # 4. 用 alpha 一键修正旧分母并加上新分母
o_i = alpha * o_i + (p_tilde @ v_tile)                 # 5. 用 alpha 一键修正旧输出并加上新输出
m_i = m_new
```

**用真实数字算一遍你就拍案叫绝了**：
假设一整行有 4 个数：`[1, 2, | 5, 3]`，我们每次只在砧板上看 2 个数（分块大小 = 2）：
- **看第一块 `[1, 2]`**：当时以为最高分是 $m_{\text{old}} = 2$，算出来的指数和是 $l_{\text{old}} = e^{1-2} + e^{2-2} = e^{-1} + e^0$。
- **端上第二块 `[5, 3]`**：糟糕！发现真正的最高分其实是 $m_{\text{new}} = 5$！难道第一块白算了、要回冷库重拿吗？
- **完全不用！** 只要把刚才的 $l_{\text{old}}$ 乘上一个缩放系数 $\alpha = e^{m_{\text{old}} - m_{\text{new}}} = e^{2 - 5} = e^{-3}$：
  $$\alpha \cdot l_{\text{old}} = e^{-3}(e^{-1} + e^0) = e^{-4} + e^{-3} = e^{1-5} + e^{2-5}$$
  **看！连第一块原来的数字是什么都不用记，乘一下 $e^{-3}$，旧的指数和瞬间严丝合缝地变成了以新最高分 `5` 为基准的精确值！**
等所有小块在砧板上流过一遍，最后在循环外面做一次除法 `out = o_i / l_i`（第 108 行），结果和暴力的 $O(N^2)$ Attention **在数学上 100% 相等**（实测误差 `< 1e-6`），而中间显存占用从 $O(N^2)$ 降到了微不足道的固定小块 `[64, 64]`！

---

## 四、 第三层基石：`vLLM` 两大绝技 —— `PagedAttention` 与 `Continuous Batching`

对应代码：[Infra/src/vllm_basics.py](file:///e:/InfraProject/Infra/src/vllm_basics.py) 与 [efficient-rl-infra/src/rollout.py](file:///e:/InfraProject/efficient-rl-infra/src/rollout.py)

### 1. `PagedAttention`（把操作系统的虚拟内存分页搬进显卡）
传统推理给每道题提前在显存里圈一块连续的大地皮（比如按最大长度 `512` 预留 `[1, 512, H, D]`）。结果这道题只写了 `80` 个词就结束了，剩下 `432` 个空车位别人也不能停，白白浪费 60%+ 显存！

打开我们手写的微型分页引擎 [MiniPagedKVCache](file:///e:/InfraProject/Infra/src/vllm_basics.py#L38-L138)：
- 它把整张显卡的 KV 显存切成无数个固定大小的小车位（**Physical Blocks 物理块**，比如每块存 `block_size = 4` 个词）：`self.k_pool` 形状为 `[总块数, 4, H, D]`。
- 每个请求手里只拿一张小纸条（**Block Table 页表** `self.block_tables[req_id]`），写一满 4 个词才现向空闲池 `_alloc_block()` 领一个新物理块——**零预留浪费！**
- **对 GRPO 最炸裂的福利 —— 零拷贝共享前缀（Prefix Block Sharing + Copy-on-Write）**：
  在 GRPO 里，同一道数学题要并行采样 $G=8$ 个不同的回答。这 8 个请求的前面 150 个题目词（Prompt）一字不差！
  看 `register_request(..., shared_prefix_from="req_A")`（第 72–87 行）：后 7 个回答**根本不用重算题目，也不用复制显存**，直接把自己的页表指向第 1 个回答的物理块编号，只把引用计数 `ref_counts[bid] += 1`！等它们开始生成各自不同的回答词时，如果碰到共享块末尾未满（第 100 行 `if self.ref_counts[tail_bid] > 1:`），才自动触发 **写时复制（Copy-on-Write）** 分家！

### 2. `Continuous Batching`（连续批处理 / 迭代级调度）
看 [compare_static_vs_continuous_batching](file:///e:/InfraProject/Infra/src/vllm_basics.py#L195-L282)：
- **Static Batching（静态批处理 = 旅游大巴发车）**：一车坐 4 个人，前 3 个人第 20 步就写完 `</answer>` 交卷了，但第 4 个人是个话痨写了 256 步——前 3 个座位只能空转陪跑到第 256 步才能发下一班车！
- **Continuous Batching（连续批处理 = 旋转寿司流水席）**：每一轮生成 1 个词后立刻检查，**谁一吐出 EOS / `</answer>` 当场结账下桌，等候区下一道题在下一毫秒立刻补进空位**！槽位有效利用率直接拉满到接近 `100%`！

---

## 五、 第四层进阶（解决 RL 爆显存头号元凶）：`Triton` 融合词表投影算子

对应代码：[RL/src/fused_ops.py](file:///e:/InfraProject/RL/src/fused_ops.py)

### 1. 为什么 `3B` 模型权重才 6GB，普通代码在 15GB T4 上一训就爆显存（OOM）？
我们来算一笔触目惊心的账！
`Qwen2.5` 的词表大小 $V = 151,936$（十五万两千个词！）。
假设一个微批次有 $N=8$ 条轨迹，每条总长度 $P+C = 512$ 个词：
- 当你调用最普通的 `logits = model(input_ids).logits` 时，最后一层 `lm_head` 会算出形状为 `[8, 512, 151936]` 的张量，一共 **`6.22 亿`** 个数字！
- 算 `F.cross_entropy` 时转成 `float32`（每个数 4 字节）占 **`2.49 GB`**；反向传播存梯度 `dLogits` 又占 **`2.49 GB`**！
- **光是最后一层算个词表概率，瞬间吃掉 `~5 GB` 显存！** 这就是为什么别人用 15GB 的 T4 根本跑不动 `Qwen2.5-3B` 的强化学习！

### 2. 你之前问过：**“Triton 是什么？现在不用 C++ 和 CUDA 了吗？”**
打开 [RL/src/fused_ops.py](file:///e:/InfraProject/RL/src/fused_ops.py#L34-L90)，你看到的就是纯正的 **OpenAI Triton GPU 内核代码**！
- 以前想写刚才说的“砧板融合算子”，必须用 **CUDA C++** 手工管理线程束（Warp）、共享内存 bank conflict、指针偏移，写一个算子要五百行 C++ 还得编译半天。
- **Triton** 允许我们直接用 **Python 语法**（加上 `@triton.jit` 装饰器），以 **一个小数据块（Block / Tile）** 为单位写逻辑，Triton 编译器会自动把它编译成媲美顶尖工程师手写 CUDA 的机器码（PTX / CUBIN）！

### 3. 逐行看懂我们的 `_online_logsoftmax_gather_fwd_kernel` 与反向原地覆写内核
在 [RL/src/common.py](file:///e:/InfraProject/RL/src/common.py#L180-L202) + [RL/src/fused_ops.py](file:///e:/InfraProject/RL/src/fused_ops.py#L34-L250) 中，我们做了三步神仙省显存操作：

1. **第一步：跳过所有 Prompt 词的 `lm_head` 投影！**
   我们用 `extract_causal_backbone_and_head(model)` 把模型拆成“躯干 `backbone`”和“词表头 `lm_head`”。躯干输出的隐藏向量维度只有 $D = 1536 \sim 2048$（比词表 $151,936$ 小 **75 倍**！）。我们**先切片只保留回答部分 `comp_hidden`**，直接省掉 40% 的无效矩阵乘法！
2. **第二步：每次只切 `tile_tokens = 256` 个词上砧板，用 Triton 算 Online-Softmax！**
   看 `_online_logsoftmax_gather_fwd_kernel`（第 35–64 行）：
   - `row = tl.program_id(axis=0)`：GPU 同时派出 256 个小分队，每个小分队负责 1 个词；
   - `for v_start in range(0, vocab_size, BLOCK_V):`：每个小分队每次只读 `2048` 个词表分数进 SRAM 寄存器，用刚才讲过的 **Online Softmax** 一边扫过 15 万个词，一边更新最大值 `m_i` 和指数和 `d_i`；
   - 扫完后算出对数分母 `lse = m_i + tl.log(d_i)`，挑出真实目标词的分数 `target_z`，存下 **`target_z - lse`** —— **整个前向传播结束后，`[256, 151936]` 的临时块立刻销毁，只留下一列一维标量 `lse`（几 KB 而已！）**！
3. **第三步：反向传播原地覆写（In-Place Gradient Overwrite）！**
   看 `_logprob_grad_inplace_bwd_kernel`（第 66–90 行）：
   反向传播算梯度时，对数交叉熵的导数公式极其优美：
   $$\frac{\partial \mathcal{L}}{\partial Z_{i,j}} = g_i \cdot \left(\mathbb{I}[j = y_i] - \exp(Z_{i,j} - \text{lse}_i)\right)$$
   我们的 Triton 反向核函数读取重算的一小块 `Z_tile`，算完梯度 `dz` 后，**直接用 `tl.store` 原地覆盖写回 `Z_tile` 自己的内存格子**，连一字节额外梯度张量都不分配！
   **这就是为什么在我们的 4 天科研任务里，哪怕分配到 15GB T4 也能稳稳训练 `Qwen2.5-3B` 纯基座模型，分配到 22.5GB L4 就能直接上 `Qwen2.5-7B`！**

---

## 六、 第五层前沿（专治 RL Rollout 慢）：复读机早停、前缀 KV 压缩与高熵分叉树

对应代码：[RL/src/tracker.py](file:///e:/InfraProject/RL/src/tracker.py#L17-L76) 与 [RL/src/infra_rollout.py](file:///e:/InfraProject/RL/src/infra_rollout.py)

### 1. 为什么 RL 训练会卡在“15% 的复读机掉队者（Stragglers）”上？
纯 Base 模型在探索难题时，经常写着写着卡壳，开始无限复读：
`"Wait, so x = 4, wait so x = 4, wait so x = 4..."` 一口气复读到第 `288` 个最大 Token 才被迫停下！
更要命的是：一个批次 24 条轨迹里，哪怕 23 条都在第 90 个词正常写完 `</answer>` 了，**只要有 1 条复读机卡到第 288 步，整张显卡都得陪它空转多跑 3 倍时间**！

看 [tracker.py](file:///e:/InfraProject/RL/src/tracker.py#L17-L36) 的 `detect_ngram_loop_cutoff` 和 [infra_rollout.py](file:///e:/InfraProject/RL/src/infra_rollout.py#L120-L185) 的 `_compacted_decode_from_kv`：
- 每生成 8 个词，滑动窗口自动扫描最近 40 个词里有没有**连续 5 个词（5-gram）重复出现 $\ge 3$ 次**；
- 一旦抓到复读机（或者正常写完 `</answer>`），立刻调用 `select_kv_batch_rows` **把这条轨迹从 `DynamicCache` 活跃矩阵里剔除出去（Active-Row Compaction）**，剩下的轨迹在变瘦的矩阵上飞速跑完！
- 在我们第 2 轮云端实测中，这一招精准剪掉了 **15.0% 的复读机轨迹**，单步耗时从 `122.1 秒` 降到 `87.8 秒`，**整场训练白捡了 80 分钟（1.35 倍端到端加速）且准确率反而更高**！

### 2. 高熵 KV 分叉树采样（`sample_tree_rollouts`）—— 把好钢用在推理最纠结的分岔路口！
打开 [RL/src/infra_rollout.py](file:///e:/InfraProject/RL/src/infra_rollout.py#L298-L448)，这是近年 MLSys / ICLR 强化学习系统论文最火的思想之一！

想想看：原版 GRPO 对同一道题从第 0 个词独立采样 $G=8$ 条轨迹，但一道题开头那句 `"<think>\nLet's denote Dorothy's friends as D. Since Charlie has 12..."` 几乎是怎么写都一样的确定性废话，8 条轨迹把一模一样的开头算了 8 遍；而真正决定生死的地方，是中间某一步**“到底该乘以 4 还是除以 4？Countdown 里到底先算 `(19 - 4)` 还是 `(8 * 3)`？”**！

怎么让代码自动找到模型“最纠结、最容易分岔”的那一步？—— **算香农信息熵（Shannon Entropy）**！
$$H_t = -\sum_{v=1}^{V} p_{t,v} \log p_{t,v}$$
- 当模型十拿九稳要输出 `"="` 时（概率 99.9%），熵 $H_t \approx 0.01$（极低）；
- 当模型站在数学推理的十字路口，觉得选 `+`、`-`、`*` 都有道理时，概率分散，**香农熵 $H_t$ 会突然冲出一个尖峰（Peak Uncertainty $t^*$）**！

于是 `sample_tree_rollouts` 分两步走：
1. **主干探路（Trunk Decode）**：每道题先跑 2 条独立主干，同时记录每一步的香农熵 `trunk_entropies` 和完整 `DynamicCache`；
2. **最高熵点 KV 切片裂变（Zero-Recompute KV Forking）**：在主干前半段找到香农熵最高的那一步 $t^*$，调用 `fork_kv_cache_at_step(trunk_cache, prefix_total_len=P + t*, num_branches=siblings)`，**直接把 `[0 : P + t*]` 的 KV 缓存切片共享给所有子分支**，从分岔路口 $t^*$ 往后裂变出 4 条不同走向的推理树枝！
既省掉了重复计算整个题目和 `<think>` 开头主干的算力，又显著提高了算点搜索题（`Countdown`）找到正确公式的概率！

---

## 七、 本地 10 秒钟零显卡动手体验全部 Infra 黑科技

等你出差回来，在本地 Windows CPU 上就能一键验证上面讲的所有数学等价性与系统基准：

```powershell
# 1. 验证手写 KV Cache 与全量重算 0 误差等价 + GQA 显存公式
cd e:\InfraProject\Infra
E:\anaconda3\envs\cook-rag\python.exe -m src.kv_cache_basics --synthetic-tiny

# 2. 验证手写 FlashAttention-2 Online Softmax 分块与暴力 O(N^2) Attention 精确相等
E:\anaconda3\envs\cook-rag\python.exe -m src.flash_attention_basics

# 3. 验证手写 Mini-PagedAttention 零拷贝前缀共享 + 静态 vs 连续批处理利用率对比
E:\anaconda3\envs\cook-rag\python.exe -m src.vllm_basics --synthetic-tiny

# 4. 在 RL 仓库一键跑完 4 种 Rollout 调度器 + Fused Tiled Logprobs 算子基准测试
cd e:\InfraProject\RL
E:\anaconda3\envs\cook-rag\python.exe -m src.benchmark_infra --synthetic-tiny
```
