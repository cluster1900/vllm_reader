---
title: "第01章 从 Transformer 到大模型推理"
status: draft
source_repository: vllm-project/vllm
source_path: ../vllm
source_commit: 0219e1a3ead00322fb63023ee511f4b0e7c22d5a
source_branch: main
source_dirty: false
verified_at: 2026-12-25
content_complete: true
runtime_verified: false
audience: "初中级程序员和软件工程类学生；具备 Python 基础，不要求推理系统背景"
pedagogy_reviewed_at: 2026-12-25
scope: "decoder-only 文本生成的最小知识闭环；不讲训练与反向传播"
prerequisites:
  - Python 基础
  - 基本线性代数直觉
---

# 第01章 从 Transformer 到大模型推理

> 一段文本如何经过模型，变成一个又一个输出 token？

## 阅读目标

本章不讨论训练、反向传播和优化器，只建立阅读 vLLM 所需的最小 decoder-only 推理模型。读完后，你可以用下面五项检查自己是否抓住主线：

- 解释 token、embedding、hidden state、logits 和 sampling 的关系。
- 画出一个 decoder-only Transformer 的单次 forward 数据流。
- 区分 prefill 与 decode 的输入形状和计算特征。
- 推导为什么 KV Cache 能减少重复计算，以及显存为何随序列增长。
- 将通用推理概念映射到 vLLM 的模型、Attention 和 Sampler 实现。

## 前置知识

具备下面三项基础即可开始；遇到陌生数学或系统概念时，本章会先给直觉和小例子，再进入源码：

- 能阅读 Python 类、函数、列表和循环。
- 知道向量是一组数字，矩阵可以对向量做线性变换。
- 知道 GPU 擅长大规模并行数值计算即可，不要求 CUDA 编程经验。

## 版本与范围

先划定本章结论成立的源码版本与边界，超出范围的实现需要重新核对源码：

- 源码仓库：`vllm-project/vllm`，绑定 revision `0219e1a3ead00322fb63023ee511f4b0e7c22d5a`（vLLM `main`，提交日期 2026-12-25；2026-12-25 核对源码引用）。
- 阅读主线：decoder-only 文本生成、vLLM V1 Engine、Llama 类模型；教学模型采用单层单头建立直觉，真实模型的多层、GQA、量化、TP 与 backend 选择在对应小节及后续章节展开。
- 复杂度公式只解释增长趋势，不代替具体 kernel benchmark。

## 核心术语

下表给出术语在本章中的工作定义，第一次阅读理解含义即可，结合调用链回看会更清楚：

| 术语 | 本章中的含义 |
|---|---|
| Token | Tokenizer 划分出的离散单位，模型实际处理的是 token ID。 |
| Vocabulary | 模型能够输出的全部 token 集合。 |
| Embedding | 将 token ID 查表转换成连续向量。 |
| Hidden state | 某个 token 在网络当前层中的向量表示。 |
| Logits | 模型对词表中每个候选 token 给出的未归一化分数。 |
| Attention | 让当前位置按相关程度聚合历史位置 Value 的计算。 |
| Causal mask | 禁止一个位置读取未来 token 的约束。 |
| RoPE | 通过旋转 Query/Key 向量注入位置信息的方法。 |
| Prefill | 处理尚未计算的 prompt token，建立 KV Cache；可拆成多个 chunk。 |
| Decode | 利用已有 KV Cache 继续生成 token。 |
| KV Cache | 保存各层历史 token 的 Key 和 Value。 |
| Sampling | 对 logits 做规则处理并选出下一个 token。 |

## 全局位置

先把一次生成压缩成一张图。Transformer 负责把已有 token 变成下一 token 的
logits；sampling 决定选择哪个 token；自回归循环把新 token 再送回模型。

```mermaid
flowchart TD
    Text[输入文本] --> Tokenizer[Tokenizer]
    Tokenizer --> IDs[token IDs]
    IDs --> Model[Decoder-only Transformer]
    Model --> Logits[最后位置 logits]
    Params[SamplingParams] --> Sampler[Sampler]
    Logits --> Sampler
    Sampler --> Next[下一个 token ID]
    Next --> Detok[增量 detokenize]
    Detok --> Output[输出文本]
    Next -. 追加到上下文 .-> IDs
```

> **读图方法：** 从上往下顺着实线箭头读一次完整生成：输入文本先变成 `token IDs`，经 Transformer 得到词表分数 `logits`，再由 `Sampler` 按 `SamplingParams` 选出 `下一个 token ID` 并转回文本；最后看右侧回到 `token IDs` 的虚线——每生成一个新 token，都会追加回上下文，触发下一轮 forward。

这张图划出两条核心边界：**模型边界**只负责输入 token IDs 和位置、输出 hidden states 或 logits；**系统边界**（多请求合批、每步调度多少 token、KV 显存如何分配）则由 vLLM 后续章节解决。

## 如何阅读本章

你可以把这一章当作推理原理的入门课，按“对象 -> 单层计算 -> 时间维度 -> 系统实现”的顺序推进：

```mermaid
flowchart LR
    A[Token 与 logits] --> B[Decoder layer]
    B --> C[QKV 与 attention]
    C --> D[RoPE 与位置]
    D --> E[Sampling]
    E --> F[Prefill / Decode]
    F --> G[KV Cache]
    G --> H[vLLM 源码映射]
```

> **读图方法：** 从左向右看本章的学习顺序：前半段建立单次 forward 的数据结构与计算，后半段引入时间维度与缓存，最后落到 vLLM 源码。箭头表示知识铺垫，不是函数调用。

- **看公式先看 shape：** Tensor（张量）可当作多维数组，shape 是各维长度（如 `[3,4]` 表示 3 行 4 列）；遇到 `[T, D] -> [T, vocab_size]` 先读成“每个待计算 token 的隐藏向量变成词表分数”，再用小数字例子建立直觉。
- **贯穿全章的类比：** token ID 是字典编号，embedding 是查到的工作向量，attention 是按相关性翻阅历史笔记，KV Cache 是整理好的历史笔记，sampler 则按候选分数做最后选择。类比只帮助入门，进入源码时以张量、位置和缓存所有权为准。
- **分遍阅读建议：** 第一遍抓图和结论，先读 1.1、1.3 的手算例子和 1.5–1.8，再读 1.2、1.4 补齐结构；第二遍手算数值例子并运行 1.8 的代码；第三遍进入 1.9 对照 vLLM 源码（TP/PP 和 GPU Model Runner 细节先只认职责，留到第 07、09 章）。
- **带着问题读：** prompt 有 4 个 token，刚采样出第一个输出时，KV Cache 里有几个位置？答案是 4——新 token 的 K/V 要等下一次 forward 才生成。

## 1.1 语言模型到底输出什么

> **本节先看：** 写代码调大模型时，我们送进去的是字符串，收回来的也是字符串；但神经网络内部其实只认整数编号和浮点数向量。本节拆开“文本 -> token ID -> 向量 -> logits”的第一段链路。

### 文本不会直接进入神经网络

神经网络只能处理数值。Tokenizer 先把字符串转换成 token ID 序列。例如下面只是
示意，不代表任何真实 tokenizer：

```text
"我喜欢读源码"
    ↓ tokenizer
[101, 4287, 2301, 992, 7612]
```

Token 不等于“单词”。同一段中文可能按字、词片段、字节或特殊组合切分；空格、
标点和前缀空格也可能属于 token 的一部分。因而：

- 字符数不能直接当作 token 数。
- 同样长度的中英文字符串可能产生不同数量的 token。
- 模型最大上下文和计费通常按 token，而不是按字符。

### Token ID 如何变成向量

模型有一张 embedding 表：

```text
embedding_table.shape = [vocab_size, hidden_size]
```

token ID 是这张表的行号。若 `vocab_size=32,000`、`hidden_size=4,096`，那么一个
token ID 会被查成一个长度为 4,096 的向量。这个向量不是人工定义的词义，而是训练
得到的数值表示。

### Logits 为什么不是概率

经过所有 decoder layers 后，模型把 hidden state 投影回词表维度：

```text
hidden state: [hidden_size]
       ↓ lm_head
logits:       [vocab_size]
```

每个 logit 对应一个候选 token。logit 越大，候选通常越有可能被选择，但 logit 本身
可以为负，也不要求总和为 1。概率需要经过 softmax：

$$
p_i = \frac{e^{z_i}}{\sum_j e^{z_j}}
$$

**白话：** softmax 把一串可正可负的分数变成一串加起来等于 1 的正数：分数越大，分到的比例越大；
比例只取决于分数之间的差距，不取决于分数本身有多大。

**其中：** $z$ 是形状 `[vocab_size]` 的分数向量，词表大小写作 $\lvert\mathcal V\rvert$（在张量形状里写 `vocab_size`）；
$z_i$ 是候选 $i$ 的 logit，$j$ 遍历全部候选；$e\approx2.718$ 是自然指数的底数；$p_i$ 是无单位的概率。

**怎么算出来：**

1. 指数 $e^{z_i}$ 把任意实数变成正数，并保持大小顺序：$z_i$ 越大，$e^{z_i}$ 越大；
2. 要让所有概率相加为 1，只需把每个正数除以它们的总和 $\sum_j e^{z_j}$，这就是分母；
3. 验证：$\sum_i p_i=\dfrac{\sum_i e^{z_i}}{\sum_j e^{z_j}}=1$。

算例：取 $z=[4,2,1,0]$（后文 temperature 一节用同一组数）。$e^4\approx54.598$、$e^2\approx7.389$、$e^1\approx2.718$、$e^0=1$，
总和约 65.705，所以 $p_0\approx54.598/65.705\approx0.8310$。两个候选分数相同时 $p=e^{z}/(2e^{z})=1/2$，各占一半。

**核对：** 随书 `softmax()`（`examples/ch01_minimal_inference.py`）按这个定义实现，只是先减去最大值（原因见 1.3 节“稳定 softmax”）；
上面的 0.8310 与 temperature 一节 $\tau=1$ 的那一列一致，由 `examples/ch01_numerical_walkthrough.py` 与
`tests/test_ch01_numerical_walkthrough.py` 固定。

实际高性能 sampler 不一定显式构造完整 softmax；数学上的概率定义与实现是否物化整张概率表是两回事（vLLM GPU Sampler 的做法见 1.5 节）。

## 1.2 Decoder-only Transformer 的最小结构

Decoder-only 模型由多层相同结构堆叠而成。以当前 revision 的 Llama 路径为例，
`LlamaModel` 持有 embedding、若干 `LlamaDecoderLayer` 和最终 RMSNorm；
`LlamaForCausalLM` 再增加 `lm_head` 与 `LogitsProcessor`。

### 单层数据流

> **本节先看：** 先用一张图看清单个 decoder layer 内部的数据走向。把它拆成上下两半会很好记：上半段做 Attention，下半段做 MLP，左侧两条绕过去的线是残差连接（residual add）。

```mermaid
flowchart TD
    X[输入 hidden state x] --> N1[RMSNorm]
    N1 --> QKV[QKV projection]
    Pos[position IDs] --> Rope[RoPE on Q and K]
    QKV --> Rope
    Rope --> Attn[Causal self-attention]
    Attn --> O[output projection]
    X --> Add1[residual add]
    O --> Add1
    Add1 --> N2[RMSNorm]
    N2 --> Gate[gate/up projections]
    Gate --> Act[SiLU and multiply]
    Act --> Down[down projection]
    Add1 --> Add2[residual add]
    Down --> Add2
    Add2 --> Y[下一层 hidden state]
```

> **读图方法：** 从顶部的 `输入 hidden state x` 向下读：先经过上半段（`RMSNorm -> QKV -> RoPE -> Causal self-attention -> output projection`），再与左侧绕下来的原始 `x` 在 `Add1` 相加；接着经过下半段（`RMSNorm -> gate/up -> SiLU and multiply -> down projection`），再与 `Add1` 的结果在 `Add2` 相加，得到送往下一层的 hidden state。

图中每个模块解决的问题不同：

- **Attention：** 在 token 位置之间交换信息。
- **MLP：** 对每个 token 的向量做非线性变换，不直接混合不同位置。
- **Residual：** 保留原输入并让深层网络更容易传递信息。
- **RMSNorm：** 控制数值尺度。它规范化的是向量，不是把值变成概率。

当前 Llama 实现使用 pre-norm 风格。`LlamaDecoderLayer.forward` 先对输入做
`input_layernorm`，执行 self-attention，再经过 `post_attention_layernorm` 和 MLP。
vLLM 的 RMSNorm 接口能够把 residual 融合进调用，因此源码中的写法和教学图不一定
逐行相同，但数据依赖一致。

### MLP 不是一个普通的两层 ReLU

当前 `LlamaMLP` 使用 gate/up 两个投影与 SiLU 门控，概念上可写成：

$$
\operatorname{MLP}(x) = W_{\mathrm{down}}\bigl(\operatorname{SiLU}(W_{\mathrm{gate}}x) \odot W_{\mathrm{up}}x\bigr)
$$

**白话：** 先把一个 token 的向量同时送进两条路：一条经过 SiLU 变成“门”（各维度放行多少），
另一条是“内容”；门和内容逐维相乘，再投影回原来的宽度。它只在每个 token 自己的向量上做运算，不混合不同位置。

**其中：** $x$ 是一个 token 的列向量（本节局部字母），shape `[D]`，$D$ 是 hidden size；
$D_{\mathrm{ff}}$ 是 MLP 中间宽度，$W_{\mathrm{gate}}$、$W_{\mathrm{up}}$ 的 shape 为 `[D_ff,D]`，$W_{\mathrm{down}}$ 为 `[D,D_ff]`；
$\odot$ 是对应位置相乘；SiLU 逐元素计算 $\operatorname{SiLU}(u)=u/(1+e^{-u})$，$u$ 是任一标量输入（本节局部字母），
可理解为按输入大小调节通过量的门：$u$ 很大时几乎原样通过，$u$ 很负时接近 0。

**怎么算出来：**

1. gate 路：$W_{\mathrm{gate}}x$ 把 `[D]` 变成 `[D_ff]`，再逐元素过 SiLU，得到 `[D_ff]` 的门值；
2. up 路：$W_{\mathrm{up}}x$ 同样把 `[D]` 变成 `[D_ff]`，是被门调节的内容；
3. $\odot$ 逐位置把门值乘到内容上，shape 仍是 `[D_ff]`；
4. $W_{\mathrm{down}}$ 把 `[D_ff]` 投回 `[D]`，这样 MLP 的输出才能与输入做 residual 相加。

教学数字算例：$D=2$、$D_{\mathrm{ff}}=1$，$W_{\mathrm{gate}}=[1,1]$、$W_{\mathrm{up}}=[1,-1]$、$W_{\mathrm{down}}=[2,3]^{\top}$，输入 $x=[1,2]$。
gate 路 $1\times1+1\times2=3$，$\operatorname{SiLU}(3)=3/(1+e^{-3})\approx2.858$；up 路 $1\times1+(-1)\times2=-1$；
逐位置相乘得 $2.858\times(-1)=-2.858$；再乘 $W_{\mathrm{down}}$ 得输出 $[2\times(-2.858),\,3\times(-2.858)]\approx[-5.715,\,-8.573]$，
shape 从 `[1]` 回到 `[2]`。

**核对：** `LlamaMLP`（`vllm/model_executor/models/llama.py`）用合并列并行线性层 `gate_up_proj`（输出宽度 `[intermediate_size] * 2`）一次算出 gate 与 up 两段，在 `forward` 中经 `maybe_fused_act_quant` 调用 `SiluAndMul`（`vllm/model_executor/layers/activation.py::SiluAndMul.forward_native` 对前半 `x[..., :d]` 做 `F.silu` 再乘后半 `x[..., d:]`），最后经行并行线性层 `down_proj` 投影回 `hidden_size`；构造函数只接受 `hidden_act == "silu"`。随书 `ToyDecoder._finish_layer`（`examples/ch01_minimal_inference.py`）中的 `silu(left) * right` 是同一个计算。

本式用列向量；下一节为了展示多 token batch，改用每行一个 token 的矩阵表示（权重相应转置）。源码中 `gate_proj` 与 `up_proj` 被合并为
`MergedColumnParallelLinear`，这是执行优化和 Tensor Parallel 布局，不改变上述数学角色。

## 1.3 Self-Attention 与张量形状

> **本节先看：** Attention 是 Transformer 里唯一在 token 之间交换信息的模块。先弄懂 vLLM 为什么把输入展平成 `[T, D]`，再用手算例子看清 Q、K、V 怎样算出输出，最后看 GQA 如何省显存。

### 先区分教学形状与 vLLM 形状

教程通常使用带 batch 和 sequence 维度的形状：

```text
X: [B, S, D]
```

- `B`：batch size。
- `S`：序列长度。
- `D`：hidden size。

vLLM 为了把不同长度请求放进同一个 step，常把本轮实际计算的 token 打包成一个
扁平维度：

```text
X: [T, D]
```

`T` 是本 step 所有被调度 token 的总数。每个请求的边界、长度和 KV 位置由
attention metadata 与 block table 描述。看到 `[T,D]` 不代表 sequence 维度消失，
而是它从规则 tensor 维度转移到了元数据。

```mermaid
flowchart LR
    Concept[教学表示 B x S x D] --> Pad[通常需要 padding]
    Requests[不同长度请求 4, 2, 1 tokens] --> Pack[按本 step 打包]
    Pack --> Flat[vLLM 常见表示 T x D]
    Meta[sequence boundaries and lengths] --> Flat
    Blocks[block tables and slots] --> Flat
```

> **读图方法：** 上下对比两种张量组织方式：最上面是教程常见的 `[B, S, D]`，短请求往往需要补 0 padding；下面一路是 vLLM 的做法——把不同长度请求（4、2、1 个 token）首尾打包成扁平的 `[T, D]`，再由下方两路元数据（序列边界/长度、block table/slot）把每个请求的逻辑范围和 KV 位置补回来。

### Q、K、V 是什么

对每个 token 的 hidden state 做三个线性投影：

$$
Q = XW_Q, \quad K = XW_K, \quad V = XW_V
$$

可以把它们理解为：

- **Query：** 当前 token 想找什么信息。
- **Key：** 当前 token 提供什么可匹配的索引特征。
- **Value：** 匹配后真正被聚合的内容。

**白话：** 同一份 hidden state $X$ 分别乘三个不同的权重矩阵，得到三种用途不同的向量：拿去“提问”的 $Q$、拿去“被匹配”的 $K$、拿去“被取走”的 $V$。

**其中：** $X$ 是这一层 `input_layernorm`（RMSNorm）之后的 hidden state，shape `[T,D]`，每行是一个 token；
$W_Q$、$W_K$、$W_V$ 是训练得到的权重。先看单个 head：用“每行一个 token”的写法，$W_Q$、$W_K$ 的 shape 是 `[D,d_h]`，$W_V$ 是 `[D,d_v]`，
于是 $Q$ 是 `[T,d_h]`、$K$ 是 `[T,d_h]`、$V$ 是 `[T,d_v]`；$d_h$ 是 Query/Key 的单 head 宽度，$d_v$ 是 Value 的单 head 宽度（Llama 里两者相等）。
真实模型有多个 head，每个 head 各有一份这样的切片，合并成一个大矩阵一次算出（见下文“Multi-Head 与 GQA”）。

**怎么算出来：**

1. 取 $X$ 的第 $t$ 行 $x_t$（$D$ 个数），乘 $W_Q$ 的每一列做点积（$D$ 次乘加），得到 $q_t$ 的一个分量；$d_h$ 个分量合起来就是 $q_t=x_tW_Q$。$K$、$V$ 同理。
2. 因此 $Q$、$K$、$V$ 的第 $t$ 行**只依赖第 $t$ 个 token**，与其他行无关：后来的 token 不会改变历史行的 $k_t$、$v_t$。这是 KV Cache 能成立的前提（1.7 节）。
3. 整个矩阵一起乘，就是把 $T$ 个 token 各做一遍：`[T,D]`·`[D,d_h]`=`[T,d_h]`。
4. 三个权重互相独立，所以 vLLM 把它们拼成一个 `qkv_proj` 一次乘出，再按 `q_size, kv_size, kv_size` 切开。

教学数字算例（与下一小节的数字一致）：取 $D=d_h=2$，三个 token 的 hidden state 为 $[1,0]$、$[0,1]$、$[1,1]$。
若 $W_K=\begin{bmatrix}1&0\\0&1\end{bmatrix}$，则 $K$ 的三行就是 $[1,0]$、$[0,1]$、$[1,1]$，正是下一小节的 $K$。
若 $W_Q=\begin{bmatrix}1&0\\0&0.5\end{bmatrix}$，当前（第 3 个）token 的 $q=[1,1]W_Q=[1\times1+1\times0,\ 1\times0+1\times0.5]=[1,0.5]$，正是下一小节的 $Q$。
$V$ 由另一个 $W_V$ 得到，下一小节直接给出结果。

**核对：** vLLM 的 `LlamaAttention.forward`（`vllm/model_executor/models/llama.py`）通过合并投影一次算出 Q/K/V，再对 Q、K 应用 RoPE（1.4 节）后交给通用 `Attention`（完整调用链见 1.9 节）。随书 `ToyDecoder._qkv`（`examples/ch01_minimal_inference.py`）同样先 RMSNorm、再投影、再对 $Q$、$K$ 做旋转。

单个 head 的 attention 为：

$$
\begin{aligned}
&\operatorname{Attention}(Q,K,V)\\
&\qquad=\operatorname{softmax}\!\left(\frac{QK^{\top}}{\sqrt{d_h}}+\mathrm{Mask}\right)V.
\end{aligned}
$$

**白话：** 每个 Query 拿去和所有“可见”的 Key 比相似度，把相似度用 softmax 变成加起来为 1 的权重，再按权重把对应的 Value 混合起来，得到这个 Query 的输出。

**其中：** 先取单 head、无 batch 的例子：若本轮有 $N_q$ 个 Query、可读取 $N_k$ 个历史及当前位置，则 $Q$ 是 `[N_q,d_h]`、$K$ 是 `[N_k,d_h]`、$V$ 是 `[N_k,d_v]`；
上标 $\top$ 表示转置，$K^{\top}$ 是 `[d_h,N_k]`；$\mathrm{Mask}$ 与分数表同形状 `[N_q,N_k]`，允许位置填 0，屏蔽位置填 $-\infty$；
softmax 对分数表的每一行（沿 key 方向）归一化。分数和权重都没有时间或字节单位。

**怎么算出来：**

1. 打分：$(QK^{\top})_{ij}=q_i\cdot k_j$，即第 $i$ 个 Query 与第 $j$ 个 Key 的点积；一次矩阵乘法得到全部 $N_q\times N_k$ 个分数，shape `[N_q,N_k]`。
2. 缩放：每个分数除以 $\sqrt{d_h}$（原因见下一段）。
3. 加 Mask：不可见位置加 $-\infty$，因为 $e^{-\infty}=0$，softmax 后权重恰为 0；可见位置加 0，分数不变。
4. softmax：对每一行取指数再除以该行之和，行内权重相加为 1。
5. 聚合：权重表 `[N_q,N_k]` 乘 $V$ 的 `[N_k,d_v]`，输出第 $i$ 行是 $\sum_j a_{ij}v_j$，即按权重混合 Value 的各行，shape `[N_q,d_v]`。
   输出与 $V$ 的量纲相同（本章的 $V$ 也没有单位）。

下一小节用 3 个 Key 把这五步逐个数字算一遍。

**核对：** `LlamaAttention.__init__`（`vllm/model_executor/models/llama.py`）计算 `self.scaling = self.head_dim**-0.5`，并在构造通用 `Attention` 时作为缩放因子传入；随书 `ToyDecoder._finish_layer`（`examples/ch01_minimal_inference.py`）先算 `dot(query, key) / math.sqrt(...)`、再 `softmax`、再按权重累加 Value。真实 backend 的 kernel 通常不物化 $\mathrm{Mask}$ 这张表，而是用 causal 参数和 metadata 达到同样的屏蔽效果（第 06 章）。

```mermaid
flowchart LR
    X["X: hidden state [N_q, D]"] --> PQ["multiply by W_Q"]
    X --> PK["multiply by W_K"]
    X --> PV["multiply by W_V"]
    PQ --> Q["Q: [N_q, d_h]"]
    PK --> K["K: [N_k, d_h] (新算 + 缓存)"]
    PV --> V["V: [N_k, d_v] (新算 + 缓存)"]
    Cached["历史 K/V Cache (decode 拼接)"] -.-> K
    Cached -.-> V
    Q --> S["scores = Q times K transposed / sqrt(d_h): [N_q, N_k]"]
    K --> S
    S --> ADD["scores + Mask"]
    M["Mask: 0 or -inf, [N_q, N_k]"] --> ADD
    ADD --> A["softmax on each row: weights a, [N_q, N_k]"]
    A --> O["weights times V: output [N_q, d_v]"]
    V --> O
```

> **读图方法：** 这是单个 head 的 attention 数据流，只表达“Q、K、V 从哪来、怎样变成输出”。先看左边三条并行的投影线：本步输入的 $N_q$ 个 token 经 `W_Q`、`W_K`、`W_V` 算出本步的 Q、K、V（prefill 无缓存时 $N_k=N_q$；decode 时经虚线接上历史 K/V Cache，因此 $N_k>N_q$）；
> 再从 `scores` 往右走，依次是缩放、加 Mask、逐行 softmax、乘 V，每个方框的 shape 对应上面五步里的 shape。
> 箭头是数据依赖，不是函数调用；图中省略了 Llama 在投影之后对 Q、K 做的 RoPE（见 1.4 节）和多个 head 的并行。

**为什么除以 $\sqrt{d_h}$？**

**白话：** $d_h$ 越大，点积的数值波动越大，softmax 容易“一边倒”；除以 $\sqrt{d_h}$ 把波动拉回到固定尺度。

**其中：** $q,k$ 是 Query、Key 中的一行（长度 $d_h$），$q_i$、$k_i$ 是它们的第 $i$ 个分量（$i$ 为局部下标）。

**怎么算出来：** 先看一个简化假设：$q,k$ 的所有分量相互独立，均值为 0、方差为 1。

1. 一个乘积项 $q_ik_i$：两个独立零均值变量的乘积，均值为 0，方差为 $\mathbb E[q_i^2]\,\mathbb E[k_i^2]=1\times1=1$；
2. 点积 $q\cdot k=\sum_i q_ik_i$ 是 $d_h$ 个相互独立的乘积项之和，均值为 0，方差为 $d_h\times1=d_h$（独立变量的方差相加）；
3. 除以 $\sqrt{d_h}$ 把方差乘以 $1/d_h$，变回 1。这解释了缩放怎样抵消维度增长带来的分数尺度变化。

例如 $d_h=128$ 时，未缩放分数的标准差是 $\sqrt{128}\approx11.3$；缩放之后回到 1。这不是实际模型分数范围的承诺。

缩放可缓解 softmax 过度集中，但不保证注意力始终平缓，也不保证训练梯度一定通畅。
真实模型的 Q/K 来自学习到的投影，并不必然符合上述独立、单位方差假设。
原论文以训练中的小梯度说明动机；本书推理路径沿用模型定义的缩放，不执行反向传播。
[原始论文](https://arxiv.org/html/1706.03762v7#S3.SS2.SSS1)给出了这一假设与推导。

还应区分**分数缩放**与**指数运算的数值稳定性**。稳定 softmax 会先减去最大分数，
例如 `[1000,999]` 先变为 `[0,-1]`，再求指数；不能声称只靠除以维度平方根就防止溢出。
本章教学函数也采用减最大值的方法。

**白话：** softmax 里每个分数同时减去同一个数，结果不变；减去最大值只是为了不让指数溢出。

**怎么算出来：** 把分子分母同乘 $e^{-c}$：$\dfrac{e^{z_i}}{\sum_j e^{z_j}}=\dfrac{e^{z_i-c}}{\sum_j e^{z_j-c}}$（$c$ 是任意常数，这里取最大分数）。
算例：$[1000,999]$ 取 $c=1000$ 得 $[0,-1]$，$e^0=1$、$e^{-1}\approx0.368$，权重为 $[1/1.368,\ 0.368/1.368]\approx[0.731,\ 0.269]$；
直接算 $e^{1000}$ 会超出 float32（上限约 $e^{88.7}$）和 float64（上限约 $e^{709.8}$）的表示范围，得到 Inf。

**核对：** 随书 `softmax()`（`examples/ch01_minimal_inference.py`）先求 `max(values)` 再相减。

### 一个可以手算的 Attention

假设当前位置是序列中的第 3 个 token，因此它能看到三个 Key。为了能手算，把 head
size 缩小为 2：

$$
\begin{aligned}
Q &= \begin{bmatrix}1.0 & 0.5\end{bmatrix},\\
K &= \begin{bmatrix}1.0&0.0\\0.0&1.0\\1.0&1.0\end{bmatrix},\\
V &= \begin{bmatrix}1.0&0.0\\0.0&2.0\\2.0&1.0\end{bmatrix}.
\end{aligned}
$$

**白话：** 这是一个为手算而编的最小例子：一个 Query 去看三个位置，每个位置有一个 Key 和一个 Value。

**其中：** 这些都是**教学数字**，不是真实模型的取值。$Q$ 是 `[N_q,d_h]`=`[1,2]`（只有当前这一个 Query，$N_q=1$）；$K$ 是 `[N_k,d_h]`=`[3,2]`、$V$ 是 `[N_k,d_v]`=`[3,2]`
（$N_k=3$，$d_h=d_v=2$）。$K$、$V$ 的三行分别对应位置 0、1、2，记作 $K_0,K_1,K_2$ 与 $V_0,V_1,V_2$。

**怎么算出来：** 当前 token 是第 3 个，位置 0、1、2 都不晚于它（包括它自己），所以这一行 $\mathrm{Mask}$ 全是 0，可以直接省掉；
真实模型里，$K$ 的前几行来自缓存，最后一行由当前 token 现算。三个 Key 选成 $[1,0]$、$[0,1]$、$[1,1]$，是为了让它们与 $Q$ 的点积各不相同。

**核对：** 这组数字与 `examples/ch01_numerical_walkthrough.py` 的 `attention_walkthrough()` 使用的 `query`、`keys`、`values` 相同，
`tests/test_ch01_numerical_walkthrough.py` 固定了下面的输出。

第一步，计算缩放点积：先对每个 Key 求点积 $Q\cdot K_j$（对应分量相乘再相加），再除以 $\sqrt{d_h}=\sqrt{2}\approx1.4142$：

| Key | 原始点积 $Q\cdot K$ | 除以 $\sqrt{2}$ 后的 score |
|---|---:|---:|
| K0 | $1.0\times1.0+0.5\times0.0=1.0$ | 0.7071 |
| K1 | $1.0\times0.0+0.5\times1.0=0.5$ | 0.3536 |
| K2 | $1.0\times1.0+0.5\times1.0=1.5$ | 1.0607 |

第二步，对 scores 做 softmax，得到权重向量 $a$：

$$
a\approx[0.3199,\;0.2246,\;0.4555].
$$

**白话：** softmax 把三个分数变成三个加起来为 1 的权重：分数最高的 K2 权重最大，K1 最小。

**其中：** $a$ 是长度 $N_k=3$ 的权重向量，$a_j$ 是第 $j$ 个 Key 的权重（无单位，$a_0+a_1+a_2=1$）。

**怎么算出来：**

1. 对三个 score 取指数：$e^{0.7071}\approx2.0281$、$e^{0.3536}\approx1.4241$、$e^{1.0607}\approx2.8883$；
2. 求和：$2.0281+1.4241+2.8883=6.3405$；
3. 每个指数除以总和：$2.0281/6.3405\approx0.3199$、$1.4241/6.3405\approx0.2246$、$2.8883/6.3405\approx0.4555$。

实现里会先减去最大分数 1.0607，三个指数变成 $0.7022$、$0.4931$、$1$，总和 $2.1953$，得到同样的 $[0.3199,0.2246,0.4555]$（见上一节的“稳定 softmax”）。
$0.3199+0.2246+0.4555=1.0000$，满足归一化。

**核对：** `attention_walkthrough()` 的 `probabilities`，由 `tests/test_ch01_numerical_walkthrough.py::test_attention_walkthrough` 检查权重之和为 1。

第三步，用权重聚合 Value：

$$
\begin{aligned}
\mathrm{output} &\approx 0.3199V_0 + 0.2246V_1 + 0.4555V_2 \\
&\approx [1.2309,\;0.9047].
\end{aligned}
$$

**白话：** 输出是三个 Value 行的加权平均：谁的权重大，输出就更像谁的 Value。

**其中：** $\mathrm{output}$ 是这个 Query 的 attention 输出，长度 $d_v=2$；$V_0,V_1,V_2$ 是上面 $V$ 的三行。

**怎么算出来：** 按分量分别加权。第 0 个分量：$0.3199\times1.0+0.2246\times0.0+0.4555\times2.0=0.3199+0+0.9110=1.2309$；
第 1 个分量：$0.3199\times0.0+0.2246\times2.0+0.4555\times1.0=0+0.4492+0.4555=0.9047$。
没有单位；每个分量都落在对应 $V$ 列的最小值与最大值之间（第 0 列在 0 到 2 之间，第 1 列在 0 到 2 之间），因为权重非负且相加为 1。

**核对：** `attention_walkthrough()` 的 `output` 与 `tests/test_ch01_numerical_walkthrough.py::test_attention_walkthrough` 的断言一致（约 `[1.2309, 0.9047]`），可直接运行 `examples/ch01_numerical_walkthrough.py` 复现。这里最容易混淆的
一点是：**Query/Key 决定权重，Value 决定被混合的内容。** Key 本身不会直接按权重
相加成为 attention 输出。

```mermaid
flowchart LR
    Q[Query Q] --> Dot[Q dot K / sqrt d_h]
    K[Keys K0 K1 K2] --> Dot
    Dot --> Weights[softmax weights]
    Weights --> Mix[weighted sum]
    V[Values V0 V1 V2] --> Mix
    Mix --> Out[attention output]
```

> **读图方法：** 从左往右看两条输入怎样分工：上方 `Query` 与 `Keys` 汇入 `Dot` 再过 `softmax`，产出 3 个加起来等于 1 的权重；下方 `Values` 不参与打分，只和这些权重在 `weighted sum` 汇合，混合出最终的 `attention output`。

### Multi-Head 与 GQA

真实模型会把 hidden 维拆成多个 heads：

| Tensor | 教学形状 | vLLM attention 层内部常见形状 |
|---|---|---|
| Query | `[B,S,H_q,d_h]` | `[T,H_q,d_h]` |
| Key | `[B,S,H_kv,d_h]` | `[T,H_kv,d_h]` |
| Value | `[B,S,H_kv,d_v]` | `[T,H_kv,d_v]` |
| Output | `[B,S,H_q,d_v]` | `[T,H_q*d_v]` |

（表中 $H_q$、$H_{\mathrm{kv}}$ 是整个模型的 head 数；vLLM 一列是一张卡上的张量，所以 Tensor Parallel 下那里实际的 head 数是每卡数量：Query 侧为 $H_q/\mathrm{TP}$，KV 侧为 $H_{\mathrm{kv,local}}$（$H_{\mathrm{kv}}\ge\mathrm{TP}$ 时等于 $H_{\mathrm{kv}}/\mathrm{TP}$）；$\mathrm{TP}=1$ 时与全模型相同。Llama 里 $d_v=d_h$。）

普通 Multi-Head Attention 中 $H_q=H_{\mathrm{kv}}$。Grouped-Query Attention（GQA）让多组
query heads 共享较少的 KV heads，即 $H_{\mathrm{kv}}<H_q$。这样可以显著减少 KV Cache，
也是容量公式必须使用 `num_key_value_heads` 而不是盲目使用
`num_attention_heads` 的原因。

**白话：** Query head 可以很多，但 Key/Value head 可以少：几个 Query head 共用同一份 K、V。共用得越多，要缓存的 K、V 就越少。

**其中：** $H_q$ 是 Query head 数，$H_{\mathrm{kv}}$ 是 KV head 数；每个 KV head 被 $H_q/H_{\mathrm{kv}}$ 个 Query head 共享，这个比值必须是整数；
$h$ 是 Query head 的序号（$0\le h<H_q$，本节局部字母）。

**怎么算出来：**

1. 把 $H_q$ 个 Query head 按序号**连续**分成 $H_{\mathrm{kv}}$ 组，每组 $H_q/H_{\mathrm{kv}}$ 个；
2. 序号为 $h$ 的 Query head 落在第 $\lfloor h\,H_{\mathrm{kv}}/H_q\rfloor$ 组，就读第几号 KV head；
3. $H_{\mathrm{kv}}=H_q$ 时每组 1 个，就是普通 Multi-Head；$H_{\mathrm{kv}}=1$ 时所有 Query head 共用一份 K、V（常称 MQA）。

教学数字算例：$H_q=8$、$H_{\mathrm{kv}}=2$，每组 $8/2=4$ 个；Query head 5 落在第 $\lfloor5\times2/8\rfloor=\lfloor1.25\rfloor=1$ 组，读 KV head 1；
Query head 0 到 3 读 KV head 0。要缓存的 K/V 只有普通 Multi-Head 的 $H_{\mathrm{kv}}/H_q=2/8=1/4$（后面的容量公式把这一点换算成字节）。

**核对：** 通用 `Attention.__init__`（`vllm/model_executor/layers/attention/attention.py`）在构造时断言 `num_heads % num_kv_heads == 0`；Triton backend 的 `TritonAttentionImpl.__init__`（`vllm/v1/attention/backends/triton_attn.py`）计算 `num_queries_per_kv = self.num_heads // self.num_kv_heads`，在 `kernel_unified_attention`（`vllm/v1/attention/ops/triton_unified_attention.py`）中第 `kv_head_idx` 号 KV head 对应的 Query head 序号正是 `kv_head_idx * num_queries_per_kv + (0 … num_queries_per_kv-1)`，即上面的“连续分组”。表中的形状来自 `Attention.forward` 的 `view(-1, self.num_heads, self.head_size)`、`view(-1, self.num_kv_heads, self.head_size)`、`view(-1, self.num_kv_heads, self.head_size_v)` 以及输出宽度 `self.num_heads * self.head_size_v`。`LlamaAttention.__init__`（`vllm/model_executor/models/llama.py`）在 TP 下按路数切分：`self.num_heads = self.total_num_heads // tp_size`、`self.num_kv_heads = max(1, self.total_num_kv_heads // tp_size)`。

```mermaid
flowchart LR
    subgraph QH["Query heads: H_q = 8"]
        q0["q head 0"]
        q1["q head 1"]
        q2["q head 2"]
        q3["q head 3"]
        q4["q head 4"]
        q5["q head 5"]
        q6["q head 6"]
        q7["q head 7"]
    end
    subgraph KVH["KV heads: H_kv = 2 (cached)"]
        kv0["KV head 0: K and V"]
        kv1["KV head 1: K and V"]
    end
    q0 --> kv0
    q1 --> kv0
    q2 --> kv0
    q3 --> kv0
    q4 --> kv1
    q5 --> kv1
    q6 --> kv1
    q7 --> kv1
```

> **读图方法：** 这是 GQA 的对应关系图（教学数字：8 个 Query head、2 个 KV head），只回答“哪个 Query head 读哪个 KV head”。左边每个方框是一个 Query head，右边每个方框是一份要缓存的 K/V；
> 箭头表示“这个 Query head 用那个 KV head 的 K、V 做 attention”，同一个 KV head 前面有 $H_q/H_{\mathrm{kv}}=4$ 条箭头。
> 把右边改成 8 个方框、一一对应就是普通 Multi-Head；改成 1 个方框就是 MQA。缓存里只存右边的方框，所以 KV Cache 随 $H_{\mathrm{kv}}$ 而不是 $H_q$ 增长。

在源码中，`LlamaAttention.forward` 完成合并 QKV 投影与 RoPE 后交给通用 `Attention.forward`，由后者把扁平 Q/K/V reshape 成多 head 维度再分发给具体 attention backend（完整调用链见 1.9 节，PagedAttention 与 backend 选择见第 06 章）。

## 1.4 Causal Mask 与 RoPE

> **本节先看：** 仅仅把 token 做点积还缺两件事：一是“不能偷看未来的 token”（Causal Mask），二是“模型要分清先后顺序”（RoPE 位置编码）。

### 为什么不能读取未来

自回归模型在位置 `i` 预测下一个 token 时，只允许读取位置 `0..i`。长度为 4 的
causal attention 可见关系如下：

| Query 位置 | K0 | K1 | K2 | K3 |
|---:|:---:|:---:|:---:|:---:|
| Q0 | 可见 | 屏蔽 | 屏蔽 | 屏蔽 |
| Q1 | 可见 | 可见 | 屏蔽 | 屏蔽 |
| Q2 | 可见 | 可见 | 可见 | 屏蔽 |
| Q3 | 可见 | 可见 | 可见 | 可见 |

![长度为四的 causal mask 可见性矩阵](figures/causal-mask.svg)

训练或 prefill 时可以一次计算所有位置，但上三角的未来位置会被 mask 成极小值，
softmax 后概率近似为 0。并行计算所有位置不等于允许看到未来。

从矩阵还能直接看出计算量增长：第 0 行读取 1 个 Key，第 1 行读取 2 个，依次到第
$S-1$ 行读取 $S$ 个，总数为 $1+2+\cdots+S=\frac{S(S+1)}{2}$。这就是 causal prefill 中
attention score 数量呈二次增长的来源。

**白话：** causal 下每一行只数“可见”的格子，总数大约是整张 $S\times S$ 表的一半。

**其中：** $S$ 是序列长度（token 数），也是表的行数和列数；第 $i$ 行（$i=0,\dots,S-1$）有 $i+1$ 个可见位置。

**怎么算出来：** 把求和正着写一遍、倒着写一遍，上下对齐相加：每一列的和都是 $S+1$，共 $S$ 列，所以两倍的总数是 $S(S+1)$，总数是 $\frac{S(S+1)}{2}$。
算例：$S=4$ 时 $1+2+3+4=10$，公式给出 $4\times5/2=10$；数上面表里的“可见”格子也是 $1+2+3+4=10$，而整张表有 $4\times4=16$ 格。

**核对：** 上面的可见性表和 `figures/causal-mask.svg` 的下三角；随书 `attention_score_counts()`（`examples/ch01_minimal_inference.py`）逐步求的就是这个和（1.7 节“计算量直觉”）。

### 只有 token 含义还不够

如果没有位置信息，“我喜欢源码”和“源码喜欢我”包含相同 token 集合，attention
难以区分顺序。Llama 使用 RoPE，把位置编码作用在 Query 和 Key 上，而不是简单加到
Value 上。

对向量中的一对维度 $(x_0,x_1)$，RoPE 可直观理解为按位置旋转：

$$
\begin{bmatrix}
x'_0 \\ x'_1
\end{bmatrix} =
\begin{bmatrix}
\cos\theta & -\sin\theta \\
\sin\theta & \cos\theta
\end{bmatrix}
\begin{bmatrix}
x_0 \\ x_1
\end{bmatrix}
$$

**白话：** 把一对数当成平面上的一个点，绕原点转 $\theta$ 角。位置越靠后，转得越多；旋转不改变点到原点的距离，所以只把位置写进了方向，没有改变向量的“强度”。

**其中：** $(x_0,x_1)$ 是 Query 或 Key 向量里的一对分量（本节局部字母），$(x'_0,x'_1)$ 是旋转后的值，$\theta$ 是旋转角（弧度）。
一个 head 的 $d_h$ 维向量被分成 $d_h/2$ 对，第 $j$ 对（$j=0,\dots,d_h/2-1$，局部下标）在位置 $\mathrm{pos}$ 的旋转角是

$$
\theta=\mathrm{pos}\cdot\omega,\qquad \omega=\mathtt{rope\_theta}^{-2j/d_h}.
$$

这里 $\omega$ 是第 $j$ 对的“每个位置转多少”（本节局部字母），$\mathtt{rope\_theta}$ 是配置里的基数（源码名 `rope_theta`，缺省 10000，各模型的配置可以不同）。
下面只讲最基本的 `rope_type="default"`；llama3、YaRN 等变体会改写 $\omega$，不在本章范围内。

**怎么算出来：**

1. 旋转矩阵从和角公式来：把点写成 $(x_0,x_1)=\lVert x\rVert(\cos\varphi,\sin\varphi)$（$\varphi$ 是它原来的角度，本节局部字母）。转 $\theta$ 之后角度变成 $\varphi+\theta$：
   $x'_0=\lVert x\rVert\cos(\varphi+\theta)=x_0\cos\theta-x_1\sin\theta$，$x'_1=\lVert x\rVert\sin(\varphi+\theta)=x_0\sin\theta+x_1\cos\theta$，
   这正是矩阵的两行；长度 $\lVert x\rVert$ 不变。
2. 频率从快到慢：$j=0$ 时 $\omega=\mathtt{rope\_theta}^{0}=1$，每个位置转 1 弧度；$j$ 越大 $\omega$ 越小，最后一对只有 $\mathtt{rope\_theta}$ 分之一的量级，相隔很远的位置才看得出差别。
3. 为什么点积里只剩相对位置：记 $R(\theta)$ 为上面的 $2\times2$ 旋转矩阵，转 $\theta_1$ 再转回 $-\theta_1$ 等于没转，所以 $R(\theta_1)^{\top}=R(-\theta_1)$，且 $R(\theta_1)^{\top}R(\theta_2)=R(\theta_2-\theta_1)$（$\theta_1,\theta_2$ 是任意两个角，本小节局部字母）。
   Query 在位置 $\mathrm{pos}_q$、Key 在位置 $\mathrm{pos}_k$ 时，同一对分量旋转后的点积是
   $(R(\mathrm{pos}_q\,\omega)q)\cdot(R(\mathrm{pos}_k\,\omega)k)=q^{\top}R(\mathrm{pos}_q\,\omega)^{\top}R(\mathrm{pos}_k\,\omega)k=q^{\top}R\bigl((\mathrm{pos}_k-\mathrm{pos}_q)\,\omega\bigr)k$，
   只取决于位置差 $\mathrm{pos}_k-\mathrm{pos}_q$，不取决于它们各自的绝对位置。这里 $q,k$ 是旋转前的这一对分量。

算例一（$\omega$ 的取值）：$d_h=4$、$\mathtt{rope\_theta}=10000$，共 2 对：$j=0$ 时 $\omega=10000^{0}=1$；$j=1$ 时 $\omega=10000^{-2/4}=1/\sqrt{10000}=0.01$。
位置 $\mathrm{pos}=3$ 的两对分别转 $3\times1=3$ 弧度和 $3\times0.01=0.03$ 弧度。

算例二（旋转本身，教学数字：取 $\theta=90^\circ$）：$(x_0,x_1)=(1,0)$，$\cos90^\circ=0$、$\sin90^\circ=1$，
$x'_0=1\times0-0\times1=0$，$x'_1=1\times1+0\times0=1$，得到 $(0,1)$；长度仍是 1。

算例三（相对位置，教学数字：取每个位置转 $90^\circ$）：$q=k=(1,0)$。Query 在位置 2、Key 在位置 0：Query 转 $180^\circ$ 得 $(-1,0)$，Key 不转，点积 $-1$；
Query 在位置 5、Key 在位置 3：Query 转 $450^\circ$（等于 $90^\circ$）得 $(0,1)$，Key 转 $270^\circ$ 得 $(0,-1)$，点积 $-1$。两种情形位置差都是 2，点积相同，与绝对位置无关。

**核对：** `LlamaAttention._init_rotary_emb`（`vllm/model_executor/models/llama.py`）固定传 `is_neox_style=True`，前向在切分出 Q、K 后立即调用 `self.rotary_emb`（完整顺序见 1.9 节）。`get_rope`（`vllm/model_executor/layers/rotary_embedding/__init__.py`）读取 `rope_theta`（缺省 `10000`），`rotary_dim` 优先取 `rope_dim`，否则按 `int(head_size * partial_rotary_factor)` 计算（`partial_rotary_factor` 缺省 `1.0`）。频率与缓存表由 `RotaryEmbeddingBase._compute_inv_freq`（由 `RotaryEmbedding` 继承）与 `_compute_cos_sin_cache`（`vllm/model_executor/layers/rotary_embedding/base.py`）预先算好；旋转计算在 `ApplyRotaryEmb.forward_static`（`vllm/model_executor/layers/rotary_embedding/common.py`）中将 neox 风格向量切成前后两半 `x1, x2`，算出 `o1 = x1 * cos - x2 * sin`、`o2 = x2 * cos + x1 * sin`。
也就是说 Llama 在 vLLM 里配对的是第 $j$ 维和第 $j+d_h/2$ 维；随书 `rotate_pairs()`（`examples/ch01_minimal_inference.py`）为了直观采用相邻两维配对，两者只是维度排列不同，旋转数学完全一致。上游测试见 `tests/kernels/core/test_rotary_embedding.py`。

```mermaid
flowchart LR
    V["Q or K of one head: d_h numbers"] --> SPLIT["split into first half x1 and second half x2"]
    SPLIT --> PAIR["pair j = (x1[j], x2[j]), j = 0 .. d_h/2 - 1"]
    POS["position pos"] --> ANG["angle of pair j: theta = pos * rope_theta^(-2j/d_h)"]
    PAIR --> ROT["rotate each pair by its own theta"]
    ANG --> ROT
    ROT --> CAT["concatenate o1 and o2: rotated vector, same shape"]
```

> **读图方法：** 这是 RoPE 在一个 head 内部的坐标映射图（neox 风格，Llama 使用）。先看最上面一路：向量被切成前后两半，第 $j$ 对由前半的第 $j$ 个数和后半的第 $j$ 个数组成（图里 x1、x2 是前后两半，不是这一对分量）；
> 再看左下的 position 一路：每一对按自己的频率算出一个角度；两路在 `rotate` 汇合，每一对各自旋转，最后把前后两半拼回原来的 shape。
> 图里没有任何新增参数，也不改变向量长度；位置只通过角度进入。

## 1.5 从 Logits 到下一个 Token

> **本节先看：** 模型本身只输出每个候选 token 的实数分数（logits），最终真正选出哪一个 token 由 Sampler 决定。先掌握 greedy、temperature、top-k、top-p 和各类约束的直觉与小算例，再看 vLLM GPU Sampler 的执行顺序。

### Greedy 与随机采样

最简单的方法是 greedy：选择最大 logit 的 token。$z_i$ 是候选 $i$ 的分数，
$i_{\mathrm{next}}$ 是选中的 token ID。

$$
i_{\mathrm{next}} = \operatorname*{arg\,max}_{i} z_i
$$

**白话：** 挑分数最高的那个候选，不做任何随机选择。

**其中：** $z_i$ 是候选 $i$ 的 logit，$i$ 遍历 $0,\dots,\lvert\mathcal V\rvert-1$；$\operatorname*{arg\,max}$ 返回使 $z_i$ 最大的下标 $i$（而不是最大值本身）；
$i_{\mathrm{next}}$ 是选中的 token ID，无单位。

**怎么算出来：** 从头到尾扫描一遍，记住当前最大的分数和它的下标，遇到更大的就更新；扫完得到的下标就是 $i_{\mathrm{next}}$。
算例：$z=[4,2,1,0]$ 时最大分数是 4，下标 0，所以 $i_{\mathrm{next}}=0$（后文 temperature 一节里的候选 A）。
如果两个分数并列最大，公式本身没有规定选谁，要看实现的并列处理规则。

**核对：** 随书 `sample_logits()`（`examples/ch01_minimal_inference.py`）在 `temperature == 0` 时直接 `max(range(len(logits)), key=logits.__getitem__)`，并列时取下标最小的；`tests/test_ch01_minimal_inference.py::test_temperature_zero_is_greedy` 检查这一分支。
vLLM GPU 路径的 `gumbel_noised_argmax`（`vllm/v1/worker/gpu/sample/gumbel.py`）在 `temp == 0.0` 时不加噪声，直接退化为普通 argmax（CPU 路径语义一致）；`SamplingParams.__post_init__`（`vllm/sampling_params.py`）会在 `temperature < _SAMPLING_EPS`（`1e-5`）时按 greedy 处理（因 $0<\tau<10^{-2}$ 已先被抬到 $10^{-2}$，实际走到 greedy 的只有 `temperature == 0`，详见 1.9 节第七步）。

给定完全相同的 logits 和并列值处理规则，greedy 总会选择同一项；但不同硬件或 batch
引起的浮点误差仍可能改变非常接近的分数，所以 `temperature=0` 不是跨环境逐字复现
的保证。随机采样则按处理后的概率分布选择。

### Temperature

Temperature 在 softmax 前缩放 logits：

$$
p_i(\tau) = \frac{\exp(z_i/\tau)}{\sum_j \exp(z_j/\tau)}, \qquad \tau>0
$$

**白话：** 先把所有 logit 都除以同一个正数 $\tau$ 再做 softmax：$\tau$ 小于 1 时分数差距被放大，分布更尖锐；大于 1 时差距被压平，分布更平。

**其中：** $\tau$ 是无单位的温度参数（$\tau>0$），与前面表示 token 数的 `T`（形状 `[T,D]` 的第 0 维）无关，所以本书把温度写成 $\tau$；
$p_i(\tau)$ 是温度为 $\tau$ 时候选 $i$ 的概率；输入和输出都是长度 $\lvert\mathcal V\rvert$ 的向量。本公式只适用于 $\tau>0$。

**怎么算出来：**

1. 把每个 logit 除以 $\tau$：$z_i/\tau$；
2. 对结果做普通 softmax（1.1 节）：取指数、除以总和；
3. 为什么能“放大/压平”：任意两个候选的概率之比是 $\dfrac{p_a}{p_b}=e^{(z_a-z_b)/\tau}$。$\tau<1$ 时指数里的差距被放大，$\tau>1$ 时被缩小；
   $\tau\to0$ 时最大分数的候选概率趋近 1，就是 greedy，所以 vLLM 把 $\tau=0$ 单独当作 greedy 处理，而不去除以 0。

算例：固定 $z=[4,2,1,0]$。$\tau=0.5$ 时 $z/\tau=[8,4,2,0]$，指数约为 $2981.0$、$54.60$、$7.389$、$1$，总和约 $3043.9$，候选 A 的概率 $2981.0/3043.9\approx97.93\%$；
$\tau=1$ 时 $z/\tau=[4,2,1,0]$，指数约 $54.60$、$7.389$、$2.718$、$1$，总和约 $65.71$，A 为 $83.10\%$；
$\tau=2$ 时 $z/\tau=[2,1,0.5,0]$，指数约 $7.389$、$2.718$、$1.649$、$1$，总和约 $12.76$，A 为 $57.93\%$。下面的表就是这样一列列算出来的。

**核对：** vLLM GPU 路径的 `_temperature_kernel`（`vllm/v1/worker/gpu/sample/gumbel.py`）逐元素执行 `logits = logits / temperature`，遇到 `temperature` 为 `0.0` 或 `1.0` 时直接跳过不改 logits（避免除以 0）；`SamplingParams`（`vllm/sampling_params.py`）把落在 $(0,0.01)$ 的 `temperature` 抬高到 `0.01`，并在 `_verify_args` 中要求其有限、非负且不超过 `2.0`。随书表格由 `temperature_rows()`（`examples/ch01_numerical_walkthrough.py`）生成，`tests/test_ch01_numerical_walkthrough.py::test_temperature_distributions_sum_to_one` 检查每组概率之和为 1。

- `0 < τ < 1`：差距被放大，分布更尖锐。
- `τ > 1`：差距被压平，选择更多样。
- 在 vLLM `SamplingParams` 中，`temperature=0` 表示 greedy。

固定 logits `[4,2,1,0]`，只改变 temperature：

| Token | Logit | `τ=0.5` | `τ=1.0` | `τ=2.0` |
|---|---:|---:|---:|---:|
| A | 4 | 97.93% | 83.10% | 57.93% |
| B | 2 | 1.79% | 11.25% | 21.31% |
| C | 1 | 0.24% | 4.14% | 12.93% |
| D | 0 | 0.03% | 1.52% | 7.84% |

![Temperature 对同一组 logits 概率分布的影响](figures/temperature-distribution.svg)

Temperature 不会改变 logit 的大小顺序（除以正数不改变大小关系），所以单纯改变 temperature 不会改变 greedy
的 argmax；它改变的是随机采样时各候选被选中的相对概率。

### Top-k 与 Top-p

> **本节先看：** Top-k 和 top-p 都是“先裁掉低概率长尾，再在剩下的候选中抽样”的过滤规则；先用手算例子理解概念，再对照 vLLM 的 Triton 与 PyTorch 实现差异。

- **Top-k：** 按最大的 `top_k` 个分数设定筛选边界；没有边界并列时保留 `top_k` 个候选。
- **Top-p：** 按概率从高到低累加，保留最短的前缀使累计概率达到 `top_p`（常称 nucleus sampling）。

仍使用 $\tau=1$ 的概率（上一节表中的第三列）：

```text
A: 0.8310
B: 0.1125    cumulative A+B = 0.9435
C: 0.0414
D: 0.0152
```

**白话：** top-k 按个数截断，top-p 按累计概率截断；留下来的候选重新归一化，被排除的概率变成 0。

**其中：** $\mathrm{top\_k}$ 是保留的候选个数；$\mathrm{top\_p}\in(0,1]$ 是累计概率阈值；$p_i$ 是候选 $i$ 在温度处理之后的概率；重新归一化后的概率是 $p_i/\sum_{j\in\mathrm{kept}}p_j$，其中 $\mathrm{kept}$ 是保留下来的候选集合，$j$ 遍历它。

**怎么算出来：**

- $\mathrm{top\_k}=2$ 保留 A、B（概率最大的两个）。保留项的概率之和是 $0.8310+0.1125=0.9435$，每项除以它：
  $0.8310/0.9435\approx88.08\%$、$0.1125/0.9435\approx11.92\%$，两者相加为 100%。
- $\mathrm{top\_p}=0.9$：从高到低累加概率。A 单独是 $0.8310<0.9$，不够；加入 B 后 $0.8310+0.1125=0.9435\ge0.9$，停止，所以也保留 A、B。
- $\tau=2$ 时概率是 $[57.93\%,\ 21.31\%,\ 12.93\%,\ 7.84\%]$：A+B 只有 $57.93\%+21.31\%=79.24\%<90\%$，还要加入 C，累计 $92.17\%\ge90\%$，所以保留 A、B、C。
  这说明 temperature 会间接改变 nucleus 的候选数量。

**核对：** 随书 `sample_logits()`（`examples/ch01_minimal_inference.py`）先按降序累加概率取 nucleus、再按 `top_k` 截断并归一化，是便于阅读的教学写法；vLLM 的真实过滤顺序与并列规则如下。

在 vLLM 中，同一 batch 内每行请求各自持有 `top_k` 与 `top_p`（`SamplingStates.add_request` 将 `top_k <= 0` 或大于词表的值规范为 `vocab_size` 表示“未启用”，`top_p = 1.0` 表示“未启用”）。每步采样时，`SamplingStates.get_top_k_top_p`（`vllm/v1/worker/gpu/sample/states.py`）先检查整批是否有任意请求启用了 `top_k` 或 `top_p`，再交给 `apply_top_k_top_p`（`vllm/v1/worker/gpu/sample/topk_topp_sampler.py`）按平台分发：

- **GPU Triton 路径（`apply_top_k_top_p_triton`，`vllm/v1/worker/gpu/sample/topk_topp_triton.py`）：** 在支持的 CUDA / ROCm GPU 上直接完成 `top_k` 与 `top_p` 过滤：先**精确保留 `k` 个候选**（第 `k` 位并列时按最小 token 下标打破并列），再保留累计概率达到 `p` 的最短前缀，被排除的位置写成 $-\infty$。
- **PyTorch 参考 / 回退路径（`apply_top_k_top_p_pytorch`）：** GPU 上若不走 Triton，就用这条排序实现。它按分数排序后屏蔽“严格小于第 `k` 大分数”的项（`logits_sort < top_k_mask`），因此像 `[4,2,2]`、`top_k=2` 这类边界并列会全部保留。测试 `TestTritonTopkTopp._compare_results`（`tests/v1/sample/test_topk_topp_sampler.py`）明确允许参考路径在边界并列时多留同分项，而 Triton 路径保留恰好 `k` 项。
- **CPU 路径：** `apply_top_k_top_p` 发现当前平台是 CPU 时，改调 `vllm/v1/worker/cpu/topk_topp_sampler.py`；那里的纯 top-k 走 `apply_top_k_only`。不要把这个 CPU 符号套到 GPU 回退路径上。

[源码] `vllm/v1/worker/gpu/sample/states.py` - `SamplingStates.add_request`、`SamplingStates.get_top_k_top_p`

[源码] `vllm/v1/worker/gpu/sample/topk_topp_sampler.py` - `apply_top_k_top_p`、`apply_top_k_top_p_pytorch`

[源码] `vllm/v1/worker/gpu/sample/topk_topp_triton.py` - `apply_top_k_top_p_triton`

[源码] `vllm/v1/worker/cpu/topk_topp_sampler.py` - `apply_top_k_top_p`、`apply_top_k_only`

[测试] `tests/v1/sample/test_topk_topp_sampler.py` - `TestTritonTopkTopp`、`test_topk_impl_equivalence`

### Penalty、Bias 与约束

生产请求通常不只有 temperature、top-k 和 top-p，还会叠加多种控制参数：

| 参数或约束 | 作用对象 | 直觉 |
|---|---|---|
| presence penalty | 是否在已生成输出中出现过 | 出现过一次就扣分，鼓励或抑制重复主题 |
| frequency penalty | 在已生成输出中的出现次数 | 出现越多，扣分越多 |
| repetition penalty | prompt 与输出中的已有 token | 按 logit 符号做倍率缩放，改变重复倾向 |
| logit bias | 指定 token IDs | 人工提高或降低候选分数 |
| allowed token IDs | 候选集合 | 只允许白名单 token，其余屏蔽 |
| bad words | token 序列 | 即将拼出禁用词时，屏蔽末尾 token |
| structured output mask | 语法允许集合 | 只保留当前 JSON/正则语法状态允许的 token |

注意 `presence_penalty` / `frequency_penalty` 只统计**已生成的输出**，而 `repetition_penalty` 同时覆盖 **prompt 与输出**。在 GPU 路径的 `PenaltiesState` 与 `_penalties_kernel`（`vllm/v1/worker/gpu/sample/penalties.py`）中，这两类历史被分别记录在 `prompt_bin_mask`（位图）和 `output_bin_counts`（输出频次）里：一个 token 只出现在 prompt 而未在输出中出现时，只会触发 `repetition_penalty`，不会触发 presence/frequency penalty。

[源码] `vllm/v1/worker/gpu/sample/penalties.py` - `PenaltiesState`、`apply_penalties`、`_penalties_kernel`

这些操作不是纯粹的“语言模型概率”，而是在模型给出 logits 之后按固定流水线逐步改写可选集合或分数。下图展示了 vLLM GPU 路径中一次采样的执行顺序：

```mermaid
flowchart TD
    Raw[logits] --> Gram[grammar bitmask: structured output]
    Gram --> Bias[logit bias, allowed IDs, min_tokens]
    Bias --> Penalty[repetition, frequency, presence penalties]
    Penalty --> Bad[bad words]
    Bad --> Custom[custom processors]
    Custom --> Thinking[thinking budget mask if enabled]
    Thinking --> Temp[temperature]
    Temp --> MinP[min-p]
    MinP --> TopKP[top-k and top-p]
    TopKP --> Gumbel[gumbel_sample]
    Gumbel --> Greedy{temperature == 0?}
    Greedy -->|是| Arg[plain argmax]
    Greedy -->|否| Noise[加 Gumbel 噪声再 argmax]
    Arg --> Token[next token ID]
    Noise --> Token
```

> **读图方法：** 从上往下沿主线读：每个方框都在就地改写 logits，直到最底部的 `gumbel_sample` 才真正选出 `next token ID`。注意两点：第一，`grammar bitmask` 在进入 `Sampler` 之前就由 `GPUModelRunner.sample` 写入 logits；第二，末尾的菱形说明 greedy 与随机采样共用同一个 `gumbel_sample` 入口，只差“是否叠加 Gumbel 噪声”。图中省略了 logprobs 计算、spec decode 的 rejection sampler 以及 FlashInfer/XPU 的 fused 分支。

对照 `Sampler`（`vllm/v1/worker/gpu/sample/sampler.py`），这条流水线有四个初学者最值得记住的工程设计：

1. **不可交换的顺序固定在 `Sampler` 中：** `logits_processors` 固定为 `LogitBiasState`（`logit_bias.py`，含 `logit_bias`、`allowed_token_ids` 与 `min_tokens` 对应的 stop token 屏蔽）→ `PenaltiesState`（`penalties.py`）→ `BadWordsState`（`bad_words.py`）→ 用户自定义的 `custom_logits_processors`。因为 bias 是加法而 repetition penalty 是乘法缩放，两者不能随意调换顺序。`ThinkingBudgetState`（思考预算掩码）**不在**这个列表里：`apply_sampling_params` 先跑完 processor 循环，再单独调用 `thinking_budget_state.apply`，防止强制结束思考的 token 被后面的缩放覆盖。若开启 trace replay，`Sampler.__call__` 还会在 `sample()` 之后用 `TraceReplayState` 覆盖已采样 token。
2. **零开销快路径：** 在 `Sampler.apply_sampling_params` 中，如果本批没有任何请求需要修改 logits（`needs_logits_processing` 全为假），就直接返回原始 logits，不做 FP32 拷贝，也不启动这些处理 kernel。
3. **不物化整张 softmax 概率表：** 默认的 `Sampler.sample` 会先传 `skip_top_k_top_p=True` 完成前面的处理，再把 top-k/top-p 延后到 `_sample_random`：当硬件支持 FlashInfer 或 XPU fused sampler，且本批满足条件（使用了 top-k/top-p、没有 greedy 请求、没有显式 per-request `seed`、且不需要返回处理后的 logprobs）时，直接调用 `flashinfer_sample` 或 `xpu_sample` 一步完成过滤与采样；否则执行 `apply_top_k_top_p` 后交给 `gumbel_sample`（通过 Gumbel-max 技巧直接对加噪 logits 做 argmax，同样无需构造完整概率表）。
4. **自定义 processor 的状态边界：** 自定义处理器继承 `LogitsProcessor`（`vllm/v1/worker/gpu/sample/logits_processor/interface.py`），每次 `apply(logits, ctx)` 收到的 `LogitsContext` 按 logits 行组织（speculative decoding 下一个请求可能占多行）；持久状态按复用的 request slot 保存，因此 `add_request` 必须完整重置该槽位，避免串用上一个请求的状态。

[源码] `vllm/v1/worker/gpu/sample/sampler.py` - `Sampler.__init__`、`Sampler.__call__`、`apply_sampling_params`、`sample`、`_sample_random`

[源码] `vllm/v1/worker/gpu/sample/gumbel.py` - `_temperature_kernel`、`gumbel_noised_argmax`、`gumbel_sample`

[源码] `vllm/v1/worker/gpu/sample/logits_processor/interface.py` - `LogitsContext`、`LogitsProcessor.add_request`、`LogitsProcessor.apply`

因此阅读采样源码时要区分三层：用户看到的**参数语义**、背后的**数学等价形式**（如 Gumbel-max 等价于按 softmax 概率抽样），以及**具体硬件 kernel 的实现**。

## 1.6 Prefill 与 Decode

假设 prompt 有 4 个 token：

```text
[我] [喜欢] [读] [源码]
```

### Prefill

Prefill 处理尚未计算的 prompt token。先看不分块、无前缀命中的简化情况：一次提交
全部 prompt token。每个位置通过 causal mask 读取自己和之前的位置，生成
所有层的初始 K/V。采样阶段只取尾部位置的 logits 选择首个输出 token；若请求
`prompt_logprobs`，还会在采样之后对 prompt 位置的 hidden states 分块另算 logits（见 1.9 节第六步）。

### Decode

首个输出 token 被追加后，下一轮只需要为这个新 token 计算新的 Q/K/V。它的 Query
读取历史 KV Cache，得到下一个 logits。之后不断重复。

```mermaid
sequenceDiagram
    participant CPU as Model Runner / CPU metadata
    participant GPU as Transformer on GPU
    participant KV as KV Cache
    participant S as Sampler

    CPU->>GPU: prefill token IDs [t0,t1,t2,t3]
    GPU->>KV: write K/V for positions 0..3
    GPU-->>S: logits at last prompt position
    S-->>CPU: sample t4
    CPU->>GPU: decode token t4 at position 4
    KV-->>GPU: read historical K/V 0..3
    GPU->>KV: append K/V for position 4
    GPU-->>S: logits for t5
    S-->>CPU: sample t5
```

> **读图方法：** 按时间从上往下读，把四条竖线看成四个角色：前四条消息是一次 prefill（一次算完 4 个 prompt token，写 0..3 号 KV，只用最后一个位置采样出 `t4`）；后五条消息是紧接着的一次 decode（只送入 `t4`，从 KV Cache 读回 0..3 号历史并追加 4 号，再采样出 `t5`）。留意新 token `t4` 是在采样后的**下一轮** forward 才写入 KV Cache 的。

### 两类工作负载为什么不同

把 prefill 和 decode 放到同一张表里横向对比，最容易看出两者为什么对硬件提出完全不同的要求：

| 对比项 | Prefill | Decode |
|---|---|---|
| 本轮新 token 数 | 通常较多 | 普通生成通常每请求 1 个 |
| 历史 KV | 起始时没有或部分命中 | 通常已有完整历史 |
| 主要并行维度 | 本层内的 prompt token、head、矩阵元素 | 请求数、head、历史长度 |
| 常见瓶颈直觉 | 大矩阵计算更突出 | 内存读取和 launch overhead 更突出 |
| 输出 | 建立 KV，产生首个采样位置 | 追加 KV，产生后续采样位置 |

同一请求的 decoder layers 依赖上一层输出，不能同时独立计算。第 09 章的流水线并行
是让不同批次占据不同层段，不会消除这个依赖。

从硬件视角，可以先比较两种常见趋势。**算术强度**指每搬运一个字节数据所做的
浮点运算量，单位为 FLOPs/byte；它帮助判断计算量与数据搬运量的相对关系。

- **较长 prefill 常更偏计算受限**：许多 token 一起做矩阵乘法，同一权重可被多个
  token 复用。但短 chunk、特定 attention、通信或 CPU 准备仍可能成为瓶颈。
- **小 batch decode 常更偏带宽或启动开销受限**：每请求本轮通常只有一个新 token，
  相对数据搬运量，计算量较小。不过多个请求合批后依然可以做矩阵乘法，并非整个
  GPU batch 永远只有一个向量。大 batch、量化、MoE、TP/CP（张量并行与上下文并行）和上下文长度都会改变瓶颈。

权重与 KV 按层和 tile 读取，不会把几十 GB 数据同时完整搬入片上 SRAM。滑动窗口、
稀疏注意力等路径也不一定读取全部历史。这里是分析直觉，不能替代指定配置的 profile。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.prepare_inputs`

[源码] `vllm/model_executor/models/llama.py` - `LlamaModel.forward` 的逐层循环

### 用三个请求理解扁平 Token Batch

假设一个调度 step 中有三个请求：

| 请求 | 已有上下文长度 | 本 step 新计算 token | 类型 |
|---|---:|---:|---|
| R0 | 0 | 4 | 新 prompt 的 prefill chunk |
| R1 | 37 | 1 | 普通 decode |
| R2 | 100 | 2 | 被切分的 prefill 或多 token 路径 |

教学框架可能构造 `[B=3,S=4,D]` 并为 R1、R2 padding。vLLM 更接近把实际工作打包：

```text
input_ids: [r0t0, r0t1, r0t2, r0t3, r1t37, r2t100, r2t101]
T = 4 + 1 + 2 = 7
hidden_states.shape = [7, D]
```

**白话：** 把三个请求本 step 要算的 token 首尾相接排成一行，$T$ 是这一行的总长度；再用“每个请求从哪里开始”和“每个请求现在一共多长”两组数字，把请求边界补回来。

**其中：** $N_{q,r}$ 是请求 $r$ 本 step 的 query token 数（表中的“本 step 新计算 token”）；$N_{\mathrm{ctx},r}$ 是它已有的上下文 token 数（表中的“已有上下文长度”，源码里的 `num_computed_tokens`）；
$S_r$ 是请求 $r$ 本 step 之后的序列长度；$\mathrm{qsl}_r$ 是 `query_start_loc[r]`，请求 $r$ 的 query 在展平 batch 里的起点；$r=0,1,2$ 是请求序号。

**怎么算出来：**

1. 总 token 数：$T=\sum_r N_{q,r}=4+1+2=7$；
2. 起点：第 0 个请求从 0 开始，后一个请求紧接在前一个之后，$\mathrm{qsl}_{r+1}=\mathrm{qsl}_r+N_{q,r}$，得 $0,\ 0+4=4,\ 4+1=5,\ 5+2=7$，即 `[0,4,5,7]`，最后一项就是 $T$；
3. 序列长度：已有上下文加本步新 token，$S_r=N_{\mathrm{ctx},r}+N_{q,r}$，得 $0+4=4$、$37+1=38$、$100+2=102$，即 `[4,38,102]`；
4. 每个 token 的位置：请求 $r$ 的第 $k$ 个新 token（$k$ 从 0 起）位置是 $N_{\mathrm{ctx},r}+k$，所以 R1 的位置是 37，R2 的是 100、101，与上面 `input_ids` 里的 `r1t37`、`r2t100`、`r2t101` 一致。

**核对：** `GPUModelRunner.prepare_inputs`（`vllm/v1/worker/gpu/model_runner.py`）对 `num_scheduled_tokens_np` 做前缀和 `np.cumsum(..., out=query_start_loc_np[1 : num_reqs + 1])`（第 0 项为 0）；`_prepare_pos_seq_lens_kernel`（`vllm/v1/worker/gpu/input_batch.py`）则按 `seq_len = num_computed_tokens + query_len` 算出各请求的当前序列长度。

仅凭这 7 个 token 无法恢复请求边界，因此还必须有：

- 每个请求本 step 的 token 数。
- query start locations，例如 `[0,4,5,7]`。
- 每个请求的完整 sequence length，例如 `[4,38,102]`。
- 当前 token 写入 KV Cache 的 slot mapping。
- 每个请求读取历史 KV 的 block table。

```mermaid
flowchart LR
    R0[R0: 4 new tokens] --> Pack[packed token dimension T=7]
    R1[R1: 1 new token] --> Pack
    R2[R2: 2 new tokens] --> Pack
    Starts[query starts 0,4,5,7] --> Meta[attention metadata]
    Lens[sequence lengths 4,38,102] --> Meta
    Tables[block tables] --> Meta
    Slots[slot mappings] --> Meta
    Pack --> Kernel[attention backend]
    Meta --> Kernel
```

> **读图方法：** 从左往右分上下两条线看：上面一路把三个请求的本步新 token 拼成总长度 `T=7` 的扁平输入；下面一路把请求起点、总长度、block table 和 slot mapping 装进 `attention metadata`。两条线在最右侧的 `attention backend` 汇合——没有下面那路元数据，kernel 就分不清这 7 个 token 各自属于谁。

这正是 vLLM 源码比普通 Transformer 教程复杂的原因：数学公式往往只写一个规则
矩阵，而推理系统必须描述每个 token 属于谁、能读哪些历史、写到哪里。

### 一个请求的状态账本

对普通自回归请求，可以用下面的账本理解状态增长：

| 时刻 | token IDs | 本轮 Query | KV Cache 中的位置 | 用于采样的 logits |
|---|---|---|---|---|
| prefill 前 | `[t0,t1,t2,t3]` | 无 | 空 | 无 |
| prefill 后 | `[t0,t1,t2,t3]` | `t0..t3` | `K/V 0..3` | position 3 |
| sample 后 | `[t0..t3,t4]` | 尚未计算 t4 | 仍为 `0..3` | 已消费 position 3 |
| decode t4 后 | `[t0..t4]` | `t4` | `K/V 0..4` | position 4 |
| sample 后 | `[t0..t5]` | 尚未计算 t5 | 仍为 `0..4` | 已消费 position 4 |

“token 已经被采样”与“这个 token 的 K/V 已经写入缓存”不是同一时刻。新 token 先由
上一位置 logits 选出，下一次 model forward 才为它计算 hidden state 与 K/V。阅读
Scheduler 和 Model Runner 时，这个一拍的差异非常重要。

“decode 每次只有一个 token”是普通自回归生成的基础直觉，但 speculative decoding、
multi-token prediction 等机制可以让一个请求在 step 中处理多个 token。第 04、07 章
会说明 vLLM 为什么以“本 step 调度多少 token”而不是僵硬的二阶段状态机建模。

## 1.7 KV Cache 为什么有效

> **本节先看：** 本节回答两个关键问题：KV Cache 为什么能大幅减少重复计算？为什么它又会很快吃光显存？

### 没有缓存会重复什么

生成新 token 后，如果把整个增长后的序列重新送入模型，历史 token 在每一层的 K/V
都会被重复计算。序列越长，浪费越大。

```mermaid
flowchart TB
    subgraph NoCache[没有 KV Cache]
      direction TB
      N1[step 1: recompute t0..t3] --> N2[step 2: recompute t0..t4]
      N2 --> N3[step 3: recompute t0..t5]
    end
    subgraph WithCache[使用 KV Cache]
      direction TB
      C1[prefill: compute t0..t3 once] --> C2[decode: compute only t4]
      C2 --> C3[decode: compute only t5]
      K[(cached K/V t0..history)] -. read .-> C2
      K -. read and append .-> C3
    end
```

> **读图方法：** 左右对照看两个框：左边没有缓存时，每多生成一个 token 都要把整条序列从头重算一遍；右边有缓存时，prompt 只在 prefill 算一次，后面每步只算新来的单个 token，同时通过虚线从 `cached K/V` 读取历史并把新算出的 K/V 追加进去。

缓存后，历史 K/V 不需要重新投影，但新 Query 仍要与历史 Keys 做 attention，并读取
历史 Values。因此 KV Cache 消除了重复投影和历史层计算，却没有让 decode 成为常数
时间；单个新 token 的 attention 工作仍随上下文长度增长。

### 为什么普通自回归推理缓存 K/V，而不长期缓存历史 Q？

Attention 同时使用 Q、K、V，为什么缓存通常只保留后两者？可以把 Q 想成当前要查询
的问题，K/V 想成可供未来查询的历史记录。这个类比限定在本章的普通因果注意力路径。

第 $t$ 个位置的 $q_t$ 用来计算该位置的 attention 输出；下一位置改用新的
$q_{t+1}$，不需要读取历史 $q_t$。相反，历史 $k_t,v_t$ 会在未来允许关注位置 $t$
的查询中继续使用，因此值得跨 step 保存。Q 在当前计算内可能被多次使用或暂存，
“不长期缓存历史 Q”不表示它只能读取一次，也不限制调试或其他算法保存中间结果。

**白话：** 每个位置的输出只需要“自己的 Query”和“所有可见位置的 Key、Value”；旧位置的 Query 用完就没用了，旧位置的 Key、Value 却会被之后每个新位置反复读到。

**其中：** $t$ 是位置序号（本章局部字母，从 0 起）；$q_t$ 是位置 $t$ 的 Query，$k_j$、$v_j$ 是位置 $j$ 的 Key、Value；位置 $t$ 的输出是 $\sum_{j\le t}a_jv_j$，权重 $a_j$ 是 softmax 之后 $q_t$ 对第 $j$ 个 Key 的权重，打分为 $q_t\cdot k_j/\sqrt{d_h}$。

**怎么算出来：**

1. 把位置 $t$ 的输出展开：打分 $q_t\cdot k_j$ 里只出现当前的 $q_t$，而 $j$ 遍历 $0,\dots,t$，所以需要 $k_0,\dots,k_t$ 和 $v_0,\dots,v_t$；
2. 到位置 $t+1$，打分换成 $q_{t+1}\cdot k_j$（$j=0,\dots,t+1$），需要 $k_0,\dots,k_{t+1}$ 和 $v_0,\dots,v_{t+1}$——旧的 $k_j,v_j$ 又用了一次，而 $q_t$ 没有再出现；
3. 算例：4 个 token 的 prompt（位置 0 到 3）生成第 5 个 token（位置 4）时，需要 $q_4$ 和 $k_0,\dots,k_4$、$v_0,\dots,v_4$；再下一步需要 $q_5$ 和 $k_0,\dots,k_5$、$v_0,\dots,v_5$。
   整个过程里没有任何一步重新用到 $q_0,\dots,q_3$，而 $k_0,v_0$ 在每一步都被读取。

**核对：** 模型侧把当前 step 的 `q, k, v` 交给通用 `Attention` 层（完整调用链见 1.9 节），由 `Attention` 把新 K/V 写入缓存并读取历史 K/V；缓存的对象只有 K 和 V，没有为历史 Q 分配缓存。

[源码] `vllm/model_executor/layers/attention/attention.py` - `Attention.forward`、`unified_kv_cache_update`

### 计算量直觉

只数 causal attention 中的 QK 点积：长度 $S$ 的完整序列约需要
$\frac{S(S+1)}{2}$ 次。带缓存的一个 decode token 只新增约 $S$ 次点积。

本章最小实验使用 $N_{\mathrm{prompt}}=128$ 的 prompt 生成 $N_{\mathrm{out}}=32$ 个 token，得到：

```text
完整重算 QK 次数: 333136
缓存路径 QK 次数: 12720
```

**白话：** 没有缓存时，每生成一个 token 都把当前整条序列重新算一遍；有缓存时，prompt 只算一次，之后每步只让新 token 的 Query 去和已有的 Key 做点积。这里数的就是这两种做法的 QK 点积次数。

**其中：** $N_{\mathrm{prompt}}=128$、$N_{\mathrm{out}}=32$ 是本章最小实验的教学数字；$S$ 是某一次计算时的序列长度（token）。第一个输出 token 来自 prefill 的 logits，所以共有 1 次长度 128 的计算加 31 次 decode。

**怎么算出来：**

1. 无缓存：32 次计算的序列长度依次是 $128,129,\dots,159$，每次需要 $S(S+1)/2$ 次点积。
   $\sum S=32\times(128+159)/2=4592$，$\sum S^2=661680$（用 $\sum_{S=1}^{n}S^2=n(n+1)(2n+1)/6$：$n=159$ 得 1352560，$n=127$ 得 690880，相减），所以总数是 $(661680+4592)/2=333136$；
2. 有缓存：prefill 一次，$128\times129/2=8256$ 次；之后 31 次 decode，序列长度依次是 $129,130,\dots,159$，每步新增 $S$ 次（新 Query 对全部 $S$ 个 Key，含它自己），
   共 $31\times(129+159)/2=31\times144=4464$ 次；合计 $8256+4464=12720$；
3. 比值 $333136/12720\approx26.2$。

**核对：** `attention_score_counts(128, 32)`（`examples/ch01_minimal_inference.py`）按上面两条逐项求和，运行 `python3 examples/ch01_minimal_inference.py` 打印 `no-cache=333136, cached=12720`（见 1.8 节）。

这里的数字只统计教学模型中的 QK score，不包含 QKV projection、MLP、kernel launch、
显存访问和 batch 效率，不能当作 26 倍端到端加速结论。

### KV Cache 容量公式

令 $M_{\mathrm{tok}}$ 表示每 token 的 KV 字节数，$b_{\mathrm{elem}}$ 表示每个
数值元素占用的字节数。基础 KV 容量可估算为：

$$
M_{\mathrm{tok}} = L(H_kd_k + H_vd_v)\,b_{\mathrm{elem}}
$$

**白话：** 生成并缓存一个 token，要在每一层各存下它的 K 和 V；这个公式数的就是“一个 token 的 K、V 一共占多少字节”。

**其中：**

- $L$：有 attention KV 的层数；
- $H_k,d_k$：Key 的 head 数和单 head 宽度（元素）；
- $H_v,d_v$：Value 的 head 数和单 head 宽度（元素）；
- $b_{\mathrm{elem}}$：每个元素占的字节数（bf16 为 2，byte/元素）；
- $M_{\mathrm{tok}}$：每 token 的 KV 字节数（byte/token）。

**怎么算出来：**

1. 一层里，一个 token 的 K 有 $H_k$ 个 head、每个 head $d_k$ 个元素，共 $H_kd_k$ 个元素；V 共 $H_vd_v$ 个元素，加起来是 $H_kd_k+H_vd_v$ 个元素；
2. 共 $L$ 层，一个 token 在所有层一共是 $L(H_kd_k+H_vd_v)$ 个元素；
3. 每个元素 $b_{\mathrm{elem}}$ 字节，乘上去得到字节数；因为数的是“每个 token”，单位是 byte/token。

单位检查：元素数 × byte/元素 = byte，每个 token 各存一份，所以是 byte/token。

**核对：** vLLM 的 `AttentionSpec`（`vllm/v1/kv_cache_interface.py`）只有一个 `num_kv_heads`，K 与 V 的宽度分别是 `head_size`、`head_size_v`（`head_size_v` 缺省等于 `head_size`）；通过 `AttentionSpec.state_content_size_bytes` 与 `KVCacheSpec.unpadded_page_size_bytes`，一个标准密集 attention page 的未填充字节数为 `num_heads * num_states * (head_size + head_size_v) * get_dtype_size(dtype)`（其中 `tokens_per_state=1` 时 `num_states` 等于 `block_size`）。除以 `block_size` 就是一层一个 token 的字节数 $H_{\mathrm{kv}}(d_k+d_v)\,b_{\mathrm{elem}}$，再乘 $L$ 层即得上式（$H_k=H_v=H_{\mathrm{kv}}$；上式允许 $H_k\ne H_v$ 是更一般的写法）。

普通 Llama 类 attention 中 Key/Value 通常拥有相同的 head 数和 head size，于是简化为：

$$
M_{\mathrm{tok}} = 2LH_{\mathrm{kv}}d_h\,b_{\mathrm{elem}}
$$

**白话：** K 和 V 一样大，所以把括号里的两项合并成“2 倍”。

**其中：** $H_{\mathrm{kv}}$ 是 KV head 数，$d_h$ 是单 head 宽度；前面的 $2$ 表示 K 和 V 两份；其余符号同上式。

**怎么算出来：** 在上式里令 $H_k=H_v=H_{\mathrm{kv}}$、$d_k=d_v=d_h$：$L(H_{\mathrm{kv}}d_h+H_{\mathrm{kv}}d_h)\,b_{\mathrm{elem}}=2LH_{\mathrm{kv}}d_h\,b_{\mathrm{elem}}$。
代入 $L=32$、$H_{\mathrm{kv}}=8$、$d_h=128$、$b_{\mathrm{elem}}=2$：$2\times32\times8\times128\times2=131072\ \mathrm{byte/token}$（下面的算例逐步展开）。

**核对：** 与下面两个算例一致；这是普通 K/V 张量的情形，MLA 等压缩缓存不在这两个式子之内（见下文）。

上述两式都以逐层保存普通 K/V 张量为前提。通用 `Attention` 接口允许 `head_size_v`
与 `head_size` 不同，此时应使用第一式，不能机械套用 `2×` 简式。

对于 MLA（多头潜在注意力），`MLAAttentionSpec`（`vllm/v1/kv_cache_interface.py`）只缓存单份潜在状态，并将 `head_size_v` 设为 0，不能把普通 K/V 公式直接套用到 MLA 上。同样地，上述公式中的 $b_{\mathrm{elem}}$ 假设每个元素占整数个字节；若使用量化 KV（如 FP8）或其他自定义存储格式，还会涉及额外 scale、打包或对齐开销，真实占用均应以对应 `KVCacheSpec.page_size_bytes` 为准。

[源码] `vllm/model_executor/layers/attention/attention.py` - `Attention.__init__`

[源码] `vllm/v1/kv_cache_interface.py` - `AttentionSpec`、`MLAAttentionSpec`

例：32 层、32 个 KV heads、head size 128、FP16/BF16（2 bytes）：

$$
\begin{aligned}
M_{\mathrm{tok}} &= 2\times32\times32\times128\times2\;\frac{\mathrm{byte}}{\mathrm{token}}
= 524288\;\frac{\mathrm{byte}}{\mathrm{token}}
= 512\,\frac{\mathrm{KiB}}{\mathrm{token}},\\
M_{2048} &= (2048\,\mathrm{token})\,M_{\mathrm{tok}} = 1\,\mathrm{GiB}.
\end{aligned}
$$

**白话：** 每个 token 要存 512 KiB，2048 个 token 就是整整 1 GiB。

**其中：** $M_{2048}$ 是 2048 个 token 的 KV 总字节数；$1\,\mathrm{KiB}=2^{10}$ byte，$1\,\mathrm{MiB}=2^{20}$ byte，$1\,\mathrm{GiB}=2^{30}$ byte；其余符号同上。

**怎么算出来：**

1. 连乘：$2\times32=64$，$64\times32=2048$，$2048\times128=262144$（元素/token），再乘每个元素的 2 字节得 $524288$ byte/token；
2. 换算单位：$524288/1024=512$，即 512 KiB/token；
3. 2048 个 token：$2048\times524288=1073741824=2^{30}$ byte，正好 1 GiB。单位检查：token × byte/token = byte。

**核对：** 与第一个通式、简式的代入一致；这个算例是 KV head 数等于 Query head 数（普通 Multi-Head）时的上界，下面的 GQA 算例是同一模型换成 8 个 KV head。

若同样模型采用 8 个 KV heads 的 GQA：

$$
\begin{aligned}
M_{\mathrm{tok}} &= 2\times32\times8\times128\times2\;\frac{\mathrm{byte}}{\mathrm{token}}
= 131072\;\frac{\mathrm{byte}}{\mathrm{token}}
= 128\,\frac{\mathrm{KiB}}{\mathrm{token}},\\
M_{2048} &= (2048\,\mathrm{token})\,M_{\mathrm{tok}} = 256\,\mathrm{MiB}.
\end{aligned}
$$

**白话：** KV head 从 32 个减到 8 个，每个 token 的字节数也降到 1/4。

**其中：** 符号同上，只有 $H_{\mathrm{kv}}$ 从 32 变成 8，其余（$L=32$、$d_h=128$、$b_{\mathrm{elem}}=2$）不变。

**怎么算出来：** $2\times32=64$，$64\times8=512$，$512\times128=65536$，$65536\times2=131072$ byte/token $=131072/1024=128$ KiB/token；
$2048\times131072=268435456=2^{28}$ byte $=256\,\mathrm{MiB}$。比值 $8/32=1/4$：$M_{\mathrm{tok}}$ 与 $H_{\mathrm{kv}}$ 成正比，其他因子都没变，所以 $128/512=1/4$，$256\,\mathrm{MiB}/1\,\mathrm{GiB}=1/4$。

**核对：** 与上一个算例相差正好 $8/32$ 倍；32 层、8 个 KV head、head size 128 只是本章选用的教学配置，真实模型的取值要读各自的配置文件。

令 $S_r$ 为请求 $r$ 缓存的 token 数，$M_{\mathrm{total}}$ 为总字节数。把公式
扩展到并发请求：

$$
M_{\mathrm{total}} \approx M_{\mathrm{tok}} \sum_r S_r
$$

**白话：** 每个请求缓存多少个 token，就乘上每 token 的字节数；所有请求加起来就是总量。

**其中：** $r$ 遍历所有并发请求，$S_r$ 的单位是 token，$M_{\mathrm{tok}}$ 是 byte/token，所以 $M_{\mathrm{total}}$ 是 byte；用 $\approx$ 是因为下一节列出的 block 对齐、前缀共享等因素没有算进去。

**怎么算出来：** 请求 $r$ 的 KV 是 $S_r$ 个 token 各 $M_{\mathrm{tok}}$ 字节，即 $S_rM_{\mathrm{tok}}$；各请求的 KV 互不重叠，加起来得 $\sum_rS_rM_{\mathrm{tok}}=M_{\mathrm{tok}}\sum_rS_r$。
算例一：8 个请求平均各缓存 2,048 token，$8\times256\,\mathrm{MiB}=2\,\mathrm{GiB}$。
算例二：1.6 节的三个请求序列长度是 $S=[4,38,102]$，共 $144$ token，用 GQA 的 $128\,\mathrm{KiB/token}$ 得 $144\times128\,\mathrm{KiB}=18432\,\mathrm{KiB}=18\,\mathrm{MiB}$。

**核对：** 这是没有计入 block 对齐和前缀共享的估算（对齐会让真实占用更大，前缀共享会让它更小）；真实的 KV block 数由第 05 章从 `KVCacheSpec` 反推。

仅基础 K/V 数值就已经如此；如果请求继续生成，缓存还会逐 token 增长。

```mermaid
flowchart LR
    subgraph L0[Layer 0]
      K0[K blocks] --- V0[V blocks]
    end
    subgraph L1[Layer 1]
      K1[K blocks] --- V1[V blocks]
    end
    subgraph LN[Layer L-1]
      KN[K blocks] --- VN[V blocks]
    end
    Tokens[每个缓存 token] --> L0
    Tokens --> L1
    Tokens --> LN
    L0 --> Memory[总 KV 显存]
    L1 --> Memory
    LN --> Memory
```

> **读图方法：** 从左到右看一个 token 在各层留下的 K/V，再把各层字节数相加。箭头表示容量的组成关系，不表示函数调用；第二遍对照公式检查层数、KV head 数与元素字节数。

这解释了为什么并发请求和长上下文会迅速消耗显存。实际 vLLM 容量还受 block 对齐、
pipeline/tensor parallel、KV dtype、滑动窗口、MLA、Mamba、prefix sharing 和运行时
预留显存影响，第 05 章会建立完整模型。

### 公式还没有包含什么

上面的容量公式只计算理想连续存放的 K/V 数值本身；真实 GPU 显存占用还会受到下面六项因素的修正：

- **Block 对齐：** 最后一个 block 可能只使用部分 token slots。
- **Tensor Parallel：** KV heads 可能分片，也可能在 KV head 少于 TP size 时复制，
  不能始终简单除以 TP size。
- **量化元数据：** FP8 等格式可能需要额外 scale。
- **混合 KV：** sliding-window、Mamba state、MLA 等不一定使用相同公式。
- **Prefix sharing：** 两个请求共享物理 blocks 时，逻辑 token 总数不等于实际占用。
- **运行时预留：** CUDA Graph、activation、workspace 和通信 buffer 也会占显存。

因此本节公式用于建立数量级直觉；第 05 章会从 `KVCacheSpec` 和实际配置反推物理
block 数，而不是只用一个理论公式决定可用容量。

### KV Cache 缓存的不是输出文本

KV Cache 是每层 attention 的中间张量，不是 token 文本、完整 hidden state 或最终
logits。它依赖模型权重、位置、token 前缀和具体层结构，不能随意跨模型复用。

## 1.8 可运行的最小推理器

本章提供一个只依赖 Python 标准库的教学实现：

- [最小推理器](../../examples/ch01_minimal_inference.py)
- [数值推导脚本](../../examples/ch01_numerical_walkthrough.py)
- [一致性测试](../../tests/test_ch01_minimal_inference.py)
- [数值推导测试](../../tests/test_ch01_numerical_walkthrough.py)
- [完整实验记录](../../experiments/ch01-minimal-inference.md)

它包含一层 decoder、一个 attention head、RMSNorm、RoPE 风格旋转、门控 MLP、
causal attention、KV Cache 和 temperature/top-k/top-p sampling。权重由固定随机种子
生成，因此输出没有语言意义；实验验证的是计算结构，不是模型质量。

### 关键接口

整个教学模型对外只暴露三个核心方法，用来直接对照“完整重算”与“prefill + 缓存 decode”两条路径：

```python
full_logits = model.forward_full(token_ids)
prefill_logits, cache = model.prefill(token_ids)
next_logits = model.decode_one(next_token_id, cache)
```

- `forward_full`：不复用缓存，完整重算序列。
- `prefill`：一次构造 prompt K/V。
- `decode_one`：只追加新 token 的 K/V，并读取全部历史缓存。

### 代码如何对应 Transformer

`ToyDecoder` 有意保留真实结构的所有关键边，同时删除并行和硬件细节：

| 教学代码 | 对应概念 | 真实 vLLM 中的扩展 |
|---|---|---|
| `embeddings[token_id]` | token embedding lookup | vocab parallel embedding、PP first rank |
| `_qkv` | RMSNorm、QKV projection、RoPE | fused QKV、多个 heads、TP shard、custom RoPE op |
| `_finish_layer` 前半 | attention score、softmax、Value 聚合 | backend metadata、KV blocks、Flash/Triton/CUDA kernel |
| `_finish_layer` 后半 | output projection、residual、gated MLP | fused activation、quantization、TP collective |
| `_logits` | LM head | vocab parallel projection、TP gather |
| `prefill` | prompt forward 和初始缓存 | packed tokens、chunked prefill、prefix cache |
| `decode_one` | 单 token cached decode | continuous batching、多请求、speculative tokens |
| `sample_logits` | temperature/top-k/top-p | per-request states、penalties、Triton/Gumbel/FlashInfer |

最重要的等价性断言是：

```python
token_ids = prompt_ids + [next_token_id]
_, cache = model.prefill(prompt_ids)
recomputed = model.forward_full(token_ids)[-1]
cached = model.decode_one(next_token_id, cache)
assert max_abs_diff(cached, recomputed) < 1e-12
```

缓存优化若改变了对应位置的数学结果，就是正确性错误，而不是允许的性能取舍。真实
低精度 kernel 可能有浮点容差，但仍需和参考实现比较，而不是只看生成文本“似乎差不多”。

### 逐步阅读 `prefill`

打开 `ToyDecoder.prefill()`，可以看到一次 prompt 前向按下面五步完成计算并建立初始缓存：

1. 每个 token 经过 `_qkv`，得到带位置的 Query/Key 和 Value。
2. 所有 Key/Value 保存到 cache；它们将在未来 decode 中重复读取。
3. 第 `i` 个 Query 只读取 `keys[:i+1]`，这就是 causal mask 的列表实现。
4. 每个位置完成 output projection、residual 和 MLP。
5. 最后 hidden state 通过 tied embedding 得到 logits。

### 逐步阅读 `decode_one`

随后的 `ToyDecoder.decode_one()` 每次只接一个新 token，沿着下面五步复用已有缓存：

1. `position=len(keys)`，因此新 token 的位置紧跟缓存末尾。
2. 只计算新 token 的 Query/Key/Value。
3. 把新 Key/Value 追加到 cache。
4. 新 Query 读取包括自己在内的全部 cached keys/values。
5. 返回新位置 logits，供下一轮 sampling 使用。

这个实现把 cache 写成 Python lists。vLLM 的关键差异不是“是否缓存”，而是如何在固定
显存池中分页管理这些 K/V，并为动态 batch 构造可被 kernel 消费的地址映射。

### 运行命令

在仓库根目录执行下面四条命令，即可复现教学推理器、数值推导脚本以及全部 6 个单元测试：

```bash
python3 examples/ch01_minimal_inference.py
python3 -m unittest tests/test_ch01_minimal_inference.py
python3 examples/ch01_numerical_walkthrough.py
python3 -m unittest tests/test_ch01_numerical_walkthrough.py
```

### 实际运行观察

运行上面四条命令，可以看到如下输出（与 [完整实验记录](../../experiments/ch01-minimal-inference.md) 一致）：

```text
prompt: <bos> 我 喜欢 读
prefill: cache entries per layer=4, max cached/full diff=0.00e+00, sampled=5:学习
decode step 1: max cached/full diff=0.00e+00, sampled=5:学习
decode step 2: max cached/full diff=0.00e+00, sampled=6:。
decode step 3: max cached/full diff=0.00e+00, sampled=6:。
QK score count example (P=128, G=32): no-cache=333136, cached=12720
```

脚本输出里的 `P`、`G` 就是正文的 $N_{\mathrm{prompt}}=128$、$N_{\mathrm{out}}=32$。prefill 先用最后位置的 logits 采样出第 1 个输出 token，随后的 3 次 decode 迭代每次都将 `decode_one()` 与完整重算 `forward_full()` 比对，最大绝对误差均为 0；4 个单元测试覆盖了 prefill 全位置一致性、连续 decode 一致性、`temperature=0` greedy 和 `top_k=1`。

数值推导脚本则复现了正文的 temperature 与手算 attention 表（输出里的 `T=0.5` 等标签对应正文中的温度 $\tau$，而非 token 数 `T`）：

```text
temperature distributions for logits [4, 2, 1, 0]
T=0.5: [0.9793, 0.0179, 0.0024, 0.0003]
T=1.0: [0.8310, 0.1125, 0.0414, 0.0152]
T=2.0: [0.5793, 0.2131, 0.1293, 0.0784]
attention scores: [0.7071, 0.3536, 1.0607]
attention probabilities: [0.3199, 0.2246, 0.4555]
attention output: [1.2309, 0.9047]
```

### 怎样正确解读这个最小实验

这个纯 Python 实现只用一层、单 head、Python 列表和随机权重，目的是验证**计算结构与数学等价性**，而不是模拟 GPU 性能：

- **它能证明：** 给定同一权重和输入，cached 与 full 重算路径数学等价；causal attention、temperature 和 Value 加权的数值与公式一致；KV Cache 确实减少了教学计数中的重复 QK 点积。
- **它不能证明：** vLLM 在真实 GPU 上一定有相同倍数的端到端加速；不同低精度 GPU kernel 逐 bit 相同；Python list 的内存布局等价于 PagedAttention 的分页物理布局；或随机权重模型具备语言质量。

## 1.9 映射到当前 vLLM 源码

> **本节先看：** 前面几节已经把原理和手算闭环讲完，本节负责把每个概念准确挂到 vLLM 的真实类和方法上。第一遍阅读只需记住“哪一层负责什么”，不必一次背完所有内部参数。

### 最小源码地图

> **本节先看：** 先用这张表建立“概念 -> 源码文件与类”的对照，后面七步会按一次前向到采样的顺序逐个拆开。

| 教学概念 | 当前源码入口 | 作用 |
|---|---|---|
| Llama 模型主体 | `vllm/model_executor/models/llama.py::LlamaModel` | embedding、decoder layers、final norm |
| 单层 decoder | `vllm/model_executor/models/llama.py::LlamaDecoderLayer` | attention、MLP、residual 与 fused RMSNorm |
| QKV 与 RoPE | `vllm/model_executor/models/llama.py::LlamaAttention` | QKV projection、split、RoPE、attention、output projection |
| 通用 attention 层 | `vllm/model_executor/layers/attention/attention.py::Attention` | 选择 backend、写 KV Cache、执行 attention |
| LM head / logits | `vllm/model_executor/models/llama.py::LlamaForCausalLM.compute_logits` | hidden states 投影到词表分数 |
| Logits processor（LM head 侧） | `vllm/model_executor/layers/logits_processor.py::LogitsProcessor` | 并行 LM head、TP gather、vocab padding 裁剪、soft cap 与 scale |
| 用户采样参数 | `vllm/sampling_params.py::SamplingParams` | temperature、top-k、top-p、penalties 等参数规范化与校验 |
| GPU 采样器 | `vllm/v1/worker/gpu/sample/sampler.py::Sampler` | 维护每请求采样状态并执行 logits 处理、过滤与采样（设计见 `docs/design/model_runner_v2.md`） |

### 模型内部调用链

> **本节先看：** 下图把一次模型前向和采样串成一条调用链。先从上往下记住“Model Runner 调模型 -> 模型输出 hidden states -> 算 logits -> Sampler 选 token”，第二遍再核对中间拆出的子模块。

```mermaid
flowchart TD
    Runner[GPUModelRunner] --> LF[LlamaForCausalLM.forward]
    LF --> LM[LlamaModel.forward]
    LM --> Layer[LlamaDecoderLayer.forward x L]
    Layer --> LA[LlamaAttention.forward]
    LA --> QKV[qkv_proj and split]
    QKV --> RoPE[rotary_emb on Q and K]
    RoPE --> A[Attention.forward]
    A --> Backend[selected attention backend]
    Layer --> MLP[LlamaMLP.forward]
    LM --> Hidden[final hidden states]
    Hidden --> CL[LlamaForCausalLM.compute_logits]
    CL --> Logits[logits]
    Logits --> Sampler[GPU Sampler]
    Sampler --> IDs[sampled token IDs]
```

> **读图方法：** 从顶部的 `GPUModelRunner` 一路向下读：上半段是模型主体（逐层做 attention 和 MLP），产出 `final hidden states`；下半段先把需要采样的位置通过 `compute_logits` 投影成 `logits`，再交给 `GPU Sampler` 选出 `sampled token IDs`。注意模型 `forward` 在 `final hidden states` 处就结束了，sampling 并不在模型类内部。

图中的 attention backend 和 sampler 内部还有按硬件与请求参数切换的分支（例如 FlashInfer / XPU fused sampler）。本章只确认模块边界，具体的 kernel 调度和 `GPUModelRunner`（`vllm/v1/worker/gpu/model_runner.py`，设计文档 `docs/design/model_runner_v2.md` 称这套实现为 Model Runner V2）的完整执行循环留到第 06、07 章展开。

### 第一步：模型对象怎样组装

`LlamaForCausalLM.__init__`（`vllm/model_executor/models/llama.py`）没有把所有计算塞进一个类，而是拆成三块：

- `self.model`：`LlamaModel`，负责 embedding、decoder layers 和 final norm。
- `self.lm_head`：`ParallelLMHead`，把 hidden size 投影到词表维度；只在最后一个 Pipeline Parallel（PP）rank 上构造真正实现，其他 rank 使用占位类 `PPMissingLayer`。
- `self.logits_processor`：`LogitsProcessor`（`vllm/model_executor/layers/logits_processor.py`），只在最后 PP rank 构造，负责执行 LM head、TP gather、裁剪 vocabulary padding、可选 soft cap 与 scale。

当 `config.tie_word_embeddings` 为真时，`self.lm_head` 通过 `tie_weights` 与 `self.model.embed_tokens` 共享权重。共享权重不代表输入输出语义相同：输入侧按 token ID 查一行，输出侧用整个权重矩阵对 hidden state 做投影，得到词表中每个候选 token 的分数。

### 第二步：`LlamaModel.forward` 怎样穿过 layers

在第一个 PP rank（单卡时它同时也是最后一个 rank）：

```text
input_ids -> embed_input_ids -> hidden_states
```

在中间或最后 PP rank，输入来自上一 stage 传来的 `IntermediateTensors`。随后 `LlamaModel.forward` 遍历当前 rank 拥有的 `[start_layer, end_layer)` 区间内的每一层。非最后 rank 会把 `hidden_states` 与 `residual` 重新打包成 `IntermediateTensors` 交给下一 stage；最后 rank 执行最终的 `self.norm(hidden_states, residual)` 并返回 `hidden_states`。

这说明教学图里的“$L$ 层连续跑完”是单设备视角。在 Pipeline Parallel 下，数学层次没有变，但层的归属和数据传递被拆到了不同进程和设备上。

### 第三步：`LlamaDecoderLayer.forward` 的 residual 为什么看起来特殊

教学伪代码通常写成：

```python
x = x + attention(norm(x))
x = x + mlp(norm(x))
```

而 `LlamaDecoderLayer.forward`（`vllm/model_executor/models/llama.py`）在层间传递一对 `(hidden_states, residual)`，把 residual 加法融合进下一次 RMSNorm 调用中：

```text
input_layernorm(hidden_states, residual)
  -> self_attn(...)
post_attention_layernorm(hidden_states, residual)
  -> mlp(...)
```

第 0 层刚进入时 `residual` 为 `None`，会先记住原 `hidden_states` 作为 `residual`；从 `post_attention_layernorm` 开始，每次调用 norm 都会顺带把上一子层的输出加回 `residual`，再对相加结果做归一化。看这类 fused 接口时要追踪返回值里哪一项是归一化后的输入、哪一项是更新后的 `residual`，避免误以为源码漏掉了残差连接。

### 第四步：QKV、RoPE 与 Attention 的边界

阅读源码时，把“模型结构层”和“系统执行层”分开看会轻松很多：

`LlamaAttention`（`vllm/model_executor/models/llama.py`）负责**模型结构相关**的部分：

1. 根据 TP size 计算本 rank 的 `num_heads` 和 `num_kv_heads`。
2. 用 `QKVParallelLinear` 一次算出合并的 QKV 张量。
3. 按 `[self.q_size, self.kv_size, self.kv_size]` 切分出 `q, k, v`。
4. 调用 `self.rotary_emb(positions, q, k)` 对 Q 和 K 应用 RoPE。
5. 调用通用 `Attention` 层 `self.attn(q, k, v)`。
6. 用行并行线性层 `self.o_proj` 投影回 hidden size。

通用 `Attention`（`vllm/model_executor/layers/attention/attention.py`）负责**推理系统相关**的部分：

1. 依据 `head_size`、`dtype`、`kv_cache_dtype`、`sliding_window`、`attn_type` 和平台能力调用 `get_attn_backend` 选择 backend（或采用显式指定的 backend）。
2. 构造 backend 实现 `self.impl`，并把本层注册到 `compilation_config.static_forward_context`。
3. 在 `Attention.forward` 中将扁平 Q/K/V reshape 为 head 维度，通过 `unified_kv_cache_update` / `unified_attention_with_output`（或对应 `torch.ops.vllm.*` custom op）读取 forward context 中的 attention metadata，写入并读取已绑定的 KV Cache，最后返回输出。

### 第五步：Hidden States 怎样成为 Logits

`LlamaForCausalLM.compute_logits` 把工作交给 `LogitsProcessor`（`vllm/model_executor/layers/logits_processor.py`），主路径如下：

```text
hidden_states
  -> _apply_head (lm_head 投影，可按配置使用指定 head_dtype)
  -> _gather_logits (TP > 1 时汇聚词表分片)
  -> 切片 [:org_vocab_size] 去掉词表 padding
  -> 可选 soft_cap
  -> 可选 scale
  -> logits
```

在多卡 Tensor Parallel 且启用 batch-sharded sampling 时，各卡还可以先只算本地词表分片再按请求归属交换结果，以节省大词表汇聚开销（细节见第 09 章）。

### 第六步：`GPUModelRunner` 怎样选择采样位置

模型 `forward` 会为本 step 所有 token 算出 hidden states，但采样阶段只需要每个请求的尾部位置（以及 speculative decoding 下的待验证 draft 位置）。`GPUModelRunner.prepare_inputs`（`vllm/v1/worker/gpu/model_runner.py`）调用 `_combine_sampled_and_draft_tokens_kernel`（`vllm/v1/worker/gpu/input_batch.py`）统一计算 `logits_indices`；随后 `GPUModelRunner.sample` 按它抽出采样行并交给 `Sampler`：

```text
hidden_states[input_batch.logits_indices]
  -> model_state.compute_sample_logits (默认调用 model.compute_logits)
  -> 可选 structured-output grammar bitmask
  -> self.sampler(logits, input_batch)
  -> SamplerOutput
```

初学者最容易在这里产生两个误解，核对源码后要专门区分开：

1. **未完成的 prefill chunk 并不是靠 `logits_indices` 跳过的。** `_combine_sampled_and_draft_tokens_kernel` 会为 batch 中每个请求统一保留尾部索引，即便该请求还处于 chunked prefill 中间；真正屏蔽未完成 chunk 发生在 `Sampler.__call__` 内部——`_get_num_sampled_and_rejected_kernel`（`vllm/v1/worker/gpu/input_batch.py`）检测到 `seq_len < prefill_len` 时将 `num_sampled` 置为 `0`，因此不会产出输出 token。
2. **`prompt_logprobs` 并不走 `logits_indices`。** 当请求需要 `prompt_logprobs` 或 `prompt_token_id_logprobs` 时，它是在 `GPUModelRunner.sample_tokens` 完成 `self.sample(...)` **之后**另行计算的：由 `PromptLogprobsWorker.compute_prompt_logprobs()` 和 `compute_prompt_token_id_logprobs()`（`vllm/v1/worker/gpu/sample/prompt_logprob.py`）按块切分 `hidden_states` 并调用 `self.model.compute_logits`，避免为整段长 prompt 一次性物化巨大的 logits 张量。

在 `GPUModelRunner.sample_tokens` 中，只有最后一个 PP rank 拥有最终 hidden states，因此由它执行 `self.sample(...)` 并通过 `self.pp_handler.broadcast(...)` 把采样结果广播给其他 PP rank；非最后 rank 只需接收广播并更新本地状态。

[源码] `vllm/v1/worker/gpu/model_runner.py` - `GPUModelRunner.prepare_inputs`、`sample`、`sample_tokens`

[源码] `vllm/v1/worker/gpu/input_batch.py` - `_combine_sampled_and_draft_tokens_kernel`、`_get_num_sampled_and_rejected_kernel`

[源码] `vllm/v1/worker/gpu/sample/prompt_logprob.py` - `PromptLogprobsWorker.compute_prompt_logprobs`、`compute_prompt_token_id_logprobs`

### 第七步：`SamplingParams` 在进入 Sampler 前做什么

请求参数不会直接扔给 GPU kernel，而是经过**两道校验门**：

1. **对象构造期（不依赖引擎配置与 prompt 长度）：** `SamplingParams.__post_init__` 与 `_verify_args`（`vllm/sampling_params.py`）完成基础规范化与范围检查：
   - 落在 $(0, 0.01)$ 的极小正温度会被警告并抬升到 `_MAX_TEMP`（`0.01`；常量名是历史遗留，实际用作正温度下界 `max(self.temperature, _MAX_TEMP)`），避免后续除法造成数值溢出。
   - `temperature` 必须有限且位于 `[0, 2]`；`top_p` 在 `(0, 1]`；`top_k` 为 `0`/`-1`（禁用）或正整数；`min_p` 在 `[0, 1]`；`presence_penalty` / `frequency_penalty` 在 `[-2, 2]`；`repetition_penalty` 必须有限且大于 0。
   - 当 `temperature < _SAMPLING_EPS`（`1e-5`）时，重置 `top_p=1.0`、`top_k=0`、`min_p=0.0`，并执行 `_verify_greedy_sampling`（例如 greedy 下要求 `n == 1`）。
   - `stop` 字符串不能为空，且需要开启 `detokenize=True`。

下面这张图把 `__post_init__` 里的先后顺序画出来——顺序决定了“到底哪些 temperature 会走到 greedy”：

```mermaid
flowchart TD
    START["SamplingParams.__post_init__"] --> CLAMP{"0 < temperature < _MAX_TEMP (1e-2)?"}
    CLAMP -- yes --> RAISE["warn, then temperature = 1e-2"]
    CLAMP -- no --> NORM
    RAISE --> NORM["normalize fields: seed -1 to None, stop str to list, dedupe stop_token_ids and bad_words"]
    NORM --> VERIFY["_verify_args: check temperature in 0 to 2, top_p, top_k, min_p, penalties"]
    VERIFY -- bad value --> ERR["raise VLLMValidationError"]
    VERIFY -- ok --> GREEDY{"temperature < _SAMPLING_EPS (1e-5)?"}
    GREEDY -- yes --> RESET["reset top_p = 1.0, top_k = 0, min_p = 0.0"]
    RESET --> CHECKN{"n > 1?"}
    CHECKN -- yes --> ERR
    CHECKN -- no --> DONE
    GREEDY -- no --> DONE["valid SamplingParams"]
```

> **读图方法：** 从顶部顺着主线向下读四道关卡：先抬高过小的正温度，再整理字段，再调用 `_verify_args` 做范围校验，最后才判断是否进入 greedy 分支；指向 `raise VLLMValidationError` 的两条分支是拒绝请求的出口。特别留意先后顺序：因为 $0<\tau<10^{-2}$ 在第一道门就被抬到了 $10^{-2}$，而 greedy 门槛是 $10^{-5}$，所以实际进入 greedy 的只有 `temperature == 0` 的请求。

2. **引擎准入期（结合引擎配置与实际 prompt 长度）：** 构造 `SamplingParams` 成功，不代表该请求一定能在当前引擎配置下运行。`InputProcessor._validate_params`（`vllm/v1/engine/input_processor.py`）会结合模型、speculative、structured output 等配置继续调用 `params.verify(...)`，并校验自定义 logits processor 与各项引擎开关的兼容性。随后 `InputProcessor.process_inputs` 拿到分词后的实际 `prompt_len`，为该请求克隆私有参数副本，并完成依赖长度的检查与默认值回填（例如缺省 `max_tokens` 按 `max_model_len - prompt_len` 补齐）。

[源码] `vllm/sampling_params.py` - `SamplingParams.__post_init__`、`_verify_args`、`_verify_greedy_sampling`

[源码] `vllm/v1/engine/input_processor.py` - `InputProcessor._validate_params`、`process_inputs`

### 源码证据矩阵

> **本节先看：** 下表把本章涉及的核心生产代码与对应的上游单元测试配对，方便你边看实现边用测试反证自己的理解。

| 结论 | 生产源码 | 相关上游测试 |
|---|---|---|
| RoPE 修改 Query/Key | `vllm/model_executor/models/llama.py::LlamaAttention.forward`、`vllm/model_executor/layers/rotary_embedding/` | `tests/kernels/core/test_rotary_embedding.py` |
| `SamplingParams` 校验与请求准入 | `vllm/sampling_params.py`、`vllm/v1/engine/input_processor.py` | `tests/test_sampling_params.py`、`tests/samplers/test_non_finite_params.py` |
| GPU Sampler（Gumbel / penalty / bad words / bias） | `vllm/v1/worker/gpu/sample/sampler.py`、`gumbel.py`、`penalties.py`、`bad_words.py`、`logit_bias.py` | `tests/v1/worker/test_gpu_gumbel_sample.py`、`tests/v1/worker/test_gpu_bad_words.py`、`tests/v1/worker/test_gpu_logit_bias.py`、`tests/v1/sample/test_sampling_params_e2e.py` |
| top-k/top-p 参考实现与 Triton kernel 等价 | `vllm/v1/worker/gpu/sample/topk_topp_sampler.py`、`vllm/v1/worker/gpu/sample/topk_topp_triton.py` | `tests/v1/sample/test_topk_topp_sampler.py` |
| Attention backend 按条件选择 | `vllm/v1/attention/selector.py` | `tests/v1/attention/test_backend_per_kind.py`、`tests/v1/attention/test_cuda_backend_probe_errors.py` |

测试不是设计文档，但它能揭示维护者认为必须保持的不变量。读完生产函数后，建议顺手翻一下对应的参数化测试和等价性测试。

## 并发、进程与设备边界

本章的数学计算最终发生在 Worker 管理的加速器（如 GPU）上，但以下工作并不属于 Transformer 层本身：

- Tokenization 和多数请求准入校验通常在前端 CPU 路径完成。
- Scheduler 决定本 step 哪些请求获得多少 token budget。
- Model Runner 把不同请求打包成扁平 GPU 输入，并构造 attention metadata。
- Attention backend 根据 metadata 和 block table 读写 KV Cache。
- Sampler 在 GPU 上完成主要的 logits 处理与采样，再把结果传回输出侧。
- Detokenization、streaming 和 stop string 判定属于输出处理路径。

因此“模型一次 forward”与“用户收到一个 token”之间隔着调度、数据准备、GPU 同步、采样、IPC 和输出处理。后续章节会逐层展开这些边界。

## 设计取舍

> **本节先看：** 下面不只说明代码怎样写，还解释为什么这样划分边界。

### 为什么缓存 K/V，而不缓存所有结果

历史 token 的 K/V 会被未来每个 Query 重复读取，缓存收益直接且稳定。虽然某些特性也会读取中间 hidden states，但普通自回归 attention 的直接依赖是每层 K/V；额外缓存全部 hidden states 会显著增加显存压力，而且无法省掉新 token 穿过各层的计算。

### 为什么不把所有请求 padding 到同一长度

规则的 `[B,S,D]` 很好理解，但线上请求的 prompt 长度差异巨大，大量 padding 会让 GPU 白算无效位置。vLLM 用“扁平打包 `[T,D]` + metadata + 分页 KV”换取更高的显存和算力利用率，代价是实现复杂度上升。

### 为什么 sampling 不塞进模型类

同一份模型 logits 可能用于 greedy、随机采样、返回 logprobs、打分或受语法约束的生成。把 sampling 独立成 Model Runner 里的专用阶段，既方便同一 batch 中不同请求各自带不同参数，也便于集中做 Triton / FlashInfer 融合优化。

## 异常路径与边界条件

> **本节先看：** 真正写代码或排错时，问题往往出在边界输入上；下面先列出本章涉及的关键防线。

- 空 decoder prompt 会在 `InputProcessor._validate_prompt_len` 被拒绝，不能假设模型可以对零 token 直接采样。
- `temperature < 0`、非有限浮点（NaN/Inf）、非法 `top_p` 或越界 token ID 应在进入 GPU kernel 前被拦截。
- `temperature=0` 走 greedy 语义，绝不能直接除以 0。
- FP16/BF16 logits 在采样前常提升为 FP32 以降低数值误差：GPU `Sampler.apply_sampling_params` 在需要修改 logits 时先拷贝到 `torch.float32`，而 `_temperature_kernel`、`_gumbel_sample_kernel`（`vllm/v1/worker/gpu/sample/gumbel.py`）以及 `_topk_log_softmax_kernel`（`vllm/v1/worker/gpu/sample/logprob.py`）在 kernel 内部也会显式转成 `tl.float32` 计算。
- EOS、stop token、stop string 和 `max_tokens` 是不同层面的停止条件，部分在 token ID 侧判断，部分需要 detokenize 后才能判断。
- KV Cache 绑定特定模型权重、位置与前缀，不能当作普通字节流随意拼接或跨模型复用。
- Speculative decoding 会在 `logits_indices` 中追加待验证的 draft 位置，structured output 会就地用 grammar bitmask 改写 logits；未完成的 prefill chunk 虽在 `logits_indices` 中占有一个尾部索引，但采样后会被置为 `num_sampled = 0` 丢弃；而 `prompt_logprobs` 并不经过 `logits_indices`，是在采样之后由 `PromptLogprobsWorker` 对 `hidden_states` 分块另算 logits。

## 最小验证实验

> **本节先看：** 下面把本章“已经跑过的教学验证”和“需要 GPU 才能跑的实机验证”分开列清。

| 验证项 | 方法 | 当前状态 | 能证明什么 |
|---|---|---|---|
| 教学模型 cached/full 等价 | Python 标准库 + 4 个单元测试 | 已运行 | KV 复用不改变教学模型计算结果 |
| Attention / temperature 数值 | 固定向量与 logits + 2 个单元测试 | 已运行 | 正文表格、公式和插图数值一致 |
| vLLM 静态调用链 | 固定 commit 的路径、符号和上游测试 | 已完成 | 当前 revision 存在所述职责边界 |
| 真实预训练模型输出 | `examples/basic/offline_inference/basic.py` | 未运行 | tokenizer、模型权重和生成闭环 |
| GPU runtime trace | NVIDIA GPU + vLLM 可运行环境 | 未运行 | 当前配置实际选择的 backend 与 kernel |

已运行的教学脚本命令、环境与输出见 [第 01 章最小推理实验记录](../../experiments/ch01-minimal-inference.md)。

### 真实 vLLM 验证清单

在具备 NVIDIA GPU、PyTorch 和已编译 vLLM 的环境中，可以运行上游自带的最小离线示例来观察真实调用栈：

```bash
cd /path/to/vllm
VLLM_LOGGING_LEVEL=DEBUG python3 examples/basic/offline_inference/basic.py
```

运行时建议至少记录以下 6 项：

1. 模型与 tokenizer 名称、revision 和 dtype。
2. 实际选中的 attention backend。
3. prompt token IDs、prompt 长度与输出 token IDs。
4. 首次 prefill 与后续 decode 各 step 的 scheduled token 数。
5. CUDA Graph 是否启用（如需观察清晰的 Python 调用栈，可另设 `enforce_eager=True` 对照）。
6. 分别跑一次 greedy（`temperature=0`）和一次随机采样请求，确认参数语义与输出差异。

当前环境无可用 GPU，因此上述实机实验尚未执行，本章也没有填写虚构的运行日志或性能数据。

## 阅读与调试指南

> **本节先看：** 排错时先定位现象属于哪一层，不要一上来就钻进最底层 kernel。

| 看到的现象 | 先检查什么 | 不要先下什么结论 |
|---|---|---|
| 相同 prompt 输出不同 | `temperature`、`seed`、`top_k`/`top_p`、模型 revision | 模型 forward 一定有 bug |
| logits shape 不像 `[B,S,vocab_size]` | `logits_indices`（各请求尾部及 spec decode 行）、扁平 token 数、TP 词表汇聚 | sequence 维度丢失 |
| 源码没看到显式 causal mask | backend metadata、kernel 的 causal 参数 | 模型允许读取未来 |
| decoder layer 没看到 `x + f(x)` | fused RMSNorm 的 `(hidden_states, residual)` 输入输出 | residual connection 被删掉 |
| KV Cache tensor 在内存中不连续 | block table 和 slot mapping | attention 读不到完整历史 |
| prefill chunk 没产出 token | 是否 `seq_len < prefill_len`（采样后被置为 `num_sampled = 0`） | sampler 丢失输出 |
| 极小的正 temperature 没按原值生效 | `SamplingParams.__post_init__` 按下界 `_MAX_TEMP`（`0.01`）抬升的逻辑 | 浮点误差随机改动参数 |
| TP 多卡只看到部分词表 logits | `LogitsProcessor` 的 TP gather 与 batch-sharded sampling（第 09 章） | LM head 漏算了词表 |

## 常见误解

> **本节先看：** 下面集中纠正初学者最容易踩的几个认知坑。

- **误解：Token 就是一个单词。** 实际切分方式由 tokenizer 决定，空格、标点和字词片段都可能成为独立 token。
- **误解：Logits 已经是概率。** Logits 是未归一化的实数分数，经过 softmax 才得到概率分布。
- **误解：Prefill 是训练。** Prefill 没有反向传播和权重更新，只是并行处理 prompt 的推理前向。
- **误解：有了 KV Cache，decode 就是 $O(1)$。** 缓存省掉了历史 token 的投影和多层前向，但新 Query 仍要读取并匹配全部历史 KV，工作量仍随上下文长度增长。
- **误解：KV Cache 保存完整 hidden states。** 标准 attention 缓存的是各层的 Key 和 Value，不是每层输出的 hidden states。
- **误解：模型 forward 直接返回文本。** 模型 forward 返回的是 hidden states 张量，投影 logits、采样和 detokenize 分别由后续组件完成。
- **误解：每次随机采样都要先算完整词表的 softmax 概率表。** GPU Sampler 可以通过 Gumbel-max 或 FlashInfer/XPU fused sampler 在不物化整张概率表的情况下得到等价的采样结果。
- **误解：源码里没有 `[B,S,D]` 就没有 batch 和 sequence。** vLLM 用扁平 `[T,D]` 配合 metadata 描述变长 batch。

## 本章小结

Decoder-only 推理是一个自回归循环：token ID 经 embedding 和多层 Transformer 变成 hidden states，LM head 投影出词表 logits，Sampler 按请求参数选出下一个 token，再把它追加回上下文继续下一轮。

Prefill 并行处理 prompt 并建立 KV Cache；decode 每轮为新 token 计算 Q/K/V，同时复用历史缓存。KV Cache 消除了大量重复计算，但显存占用随层数、KV head 数、head 宽度、元素字节数和并发总 token 数线性增长。vLLM 后续章节的核心，正是在多个变长请求之间高效调度这些 token 计算与分页 KV 存储。

## 自检问题

> **本节先看：** 建议先合上正文，用自己的话回答下面 5 个问题；能讲清因果并画出数据流，才算真正吃透本章。

1. 为什么 prefill 能一次并行处理多个位置，却没有违反 causal 约束？
2. 一个模型从 32 个 KV heads 改为 8 个 KV heads，其他条件不变时，每 token KV Cache 理论容量怎样变化？为什么 Query heads 可以保持 32 不变？
3. 为什么有了 KV Cache 后，新生成的 token 仍需要经过所有 decoder layers？
4. 在 vLLM 中看到 hidden state 形状 `[T,D]` 时，靠哪些信息才能还原每个请求的 sequence 边界？
5. 为什么 `temperature=0` 应走 greedy 分支，而不是直接套用 $z_i/\tau$？

## 源码追踪题

> **本节先看：** 如果你已经把概念看懂，可以照着这 5 个任务打开 `../vllm` 动手追一遍真实代码。

1. 从 `LlamaForCausalLM.forward` 追踪到一次 `Attention.forward`，记录每一跳的输入和输出。
2. 在 `LlamaAttention.__init__` 和 `LlamaAttention.forward` 中标注 Q/K/V split 后的本 rank 维度来源。
3. 找到 `Attention.__init__` 调用 `get_attn_backend` 的位置，列出影响 backend 选择的至少四个条件。
4. 对照 `Sampler.apply_sampling_params` 中 bias、penalty、bad words 与 temperature、min-p、top-k/top-p 的先后顺序，说明为什么 `sample()` 要把 top-k/top-p 延后到 `_sample_random` 执行。
5. 从 `GPUModelRunner.sample_tokens` 追踪到 `model.compute_logits` 和 `self.sampler`，说明为什么模型类本身没有 `sample()` 入口。

## 自检题参考答案

<details>
<summary>1. 为什么 prefill 并行处理多个位置仍然保持 causal？</summary>

并行说的是 GPU 同时计算多个位置的 Query；可见性则由 causal mask 或 backend 等价的因果边界约束保证。位置 `i` 的 Query 只会聚合 `0..i` 的 K/V，未来位置即使在同一个张量里，其打分也会被屏蔽。
</details>

<details>
<summary>2. 从 32 个 KV heads 改为 8 个，KV 容量怎样变化？</summary>

在层数、head 宽度、dtype 和 token 数不变且 K/V 形状相同的条件下，每 token 容量 $M_{\mathrm{tok}}=2LH_{\mathrm{kv}}d_h\,b_{\mathrm{elem}}$ 与 $H_{\mathrm{kv}}$ 成正比，因此降为原来的 $8/32=1/4$。Query heads 仍可保持 32，让每 4 个 Query head 共享 1 个 KV head，这就是 GQA。
</details>

<details>
<summary>3. 为什么有 KV Cache 后，新 token 仍要经过所有 decoder layers？</summary>

KV Cache 只保存历史 token 在每层的 K/V。新 token 在第 0 层算出的输出是第 1 层的输入，因此必须逐层计算自己的 Q/K/V、attention、MLP 和 residual；缓存省去的是重复计算历史 token 的各层结果。
</details>

<details>
<summary>4. `[T,D]` 中怎样恢复请求边界？</summary>

依靠 Model Runner 构造的元数据，包括每个请求本步调度的 token 数、`query_start_loc`、`seq_lens`，以及用于 KV 寻址的 `block_tables` 和 `slot_mapping`。仅凭扁平张量本身无法恢复边界。
</details>

<details>
<summary>5. 为什么 `temperature=0` 不能直接计算 `logits / temperature`？</summary>

除以 0 在数学和浮点运算中都没有定义，会产生 Inf/NaN。`temperature=0` 的语义是 greedy（选最大 logit），因此 `SamplingParams` 会重置随机过滤参数，GPU Sampler 的 temperature kernel 直接跳过除法，并在 `gumbel_noised_argmax` 中不加噪声、退化为普通 argmax。
</details>

## 未解决问题

这些问题留到后续章节逐一回答：

- 不同长度的请求如何拼成一个无需大量 padding 的 step？见第 04 章。
- KV Cache 怎样分页、共享、释放和淘汰？见第 05 章。
- `[T,D]` 中的 token 怎样通过 block table 找到非连续 KV？见第 06 章。
- GPU Model Runner 如何准备张量、执行 forward 和 sampling？见第 07 章。
- CUDA Graph 为什么要求稳定地址和 shape？见第 08 章。

## 源码与资料索引

> **本节先看：** 需要回查源码或测试时，优先按下面的完整路径和符号名定位。

- `vllm/model_executor/models/llama.py`
  - `LlamaMLP`
  - `LlamaAttention`
  - `LlamaDecoderLayer`
  - `LlamaModel`
  - `LlamaForCausalLM`
- `vllm/model_executor/layers/activation.py::SiluAndMul`
- `vllm/model_executor/layers/attention/attention.py::Attention`
- `vllm/model_executor/layers/rotary_embedding/`
- `vllm/model_executor/layers/logits_processor.py::LogitsProcessor`
- `vllm/sampling_params.py::SamplingParams`
- `vllm/v1/engine/input_processor.py::InputProcessor`
- `vllm/v1/kv_cache_interface.py`（`AttentionSpec`、`MLAAttentionSpec`）
- `vllm/v1/worker/gpu/sample/topk_topp_sampler.py`、`vllm/v1/worker/gpu/sample/topk_topp_triton.py`、`vllm/v1/worker/cpu/topk_topp_sampler.py`
- `vllm/v1/worker/gpu/model_runner.py::GPUModelRunner`
- `vllm/v1/worker/gpu/input_batch.py`（`_combine_sampled_and_draft_tokens_kernel`、`_get_num_sampled_and_rejected_kernel`）
- `vllm/v1/worker/gpu/sample/sampler.py::Sampler`
- `vllm/v1/worker/gpu/sample/prompt_logprob.py::PromptLogprobsWorker`
- `vllm/v1/worker/gpu/sample/gumbel.py`、`penalties.py`、`bad_words.py`、`logit_bias.py`
- `vllm/v1/worker/gpu/sample/logits_processor/interface.py`
- `docs/design/model_runner_v2.md`
- `tests/test_sampling_params.py`、`tests/samplers/test_non_finite_params.py`
- `tests/v1/worker/test_gpu_gumbel_sample.py`、`tests/v1/worker/test_gpu_bad_words.py`、`tests/v1/worker/test_gpu_logit_bias.py`
- `tests/v1/sample/test_sampling_params_e2e.py`、`tests/v1/sample/test_topk_topp_sampler.py`
- `tests/kernels/core/test_rotary_embedding.py`
- `tests/v1/attention/test_backend_per_kind.py`、`tests/v1/attention/test_cuda_backend_probe_errors.py`
- `examples/basic/offline_inference/basic.py`
- [第 01 章实验记录](../../experiments/ch01-minimal-inference.md)

## 完成状态

> **本节先看：** 这里区分正文完成、静态源码核对和真实 GPU 运行验证。没有在 GPU 上实际执行过的实验，不会提前标成已验证。

- [x] 核心概念从 token 讲到自回归循环。
- [x] Attention、RoPE、sampling、prefill/decode、KV Cache 均配有直觉、小例子、公式与图示。
- [x] 提供可运行的最小模型、数值推导脚本和 6 个单元测试。
- [x] 映射到固定 commit（`0219e1a3ead00322fb63023ee511f4b0e7c22d5a`）的 Llama、Attention、LogitsProcessor 和 GPU Sampler。
- [x] 包含异常路径、设计取舍、自检题、答案和源码追踪题。
- [ ] 在真实 NVIDIA GPU 上执行预训练模型与 vLLM runtime trace。

本章正文与静态源码核对已完成，`content_complete=true`；`runtime_verified=false`，待 GPU 动态验证。
