# Score Centering：把 RL 更新里的漂移减掉

在大模型强化学习（RL）中，通常由**推理引擎**（sampler）负责生成回答（rollout），再由**训练引擎**（trainer）重新前向计算并求梯度。即便两边加载的是同一份权重，精度差异、算子规约顺序、MoE 路由或异步训练中的旧权重，都会让 sampler 实际采样时的概率分布 $q$ 与 trainer 重新算出的概率分布 $p_\theta$ 不完全一致——也就是发生 **off-policy（异策略：采样分布与当前训练分布不同）** 偏离。

**Score Centering**（SC，分数函数中心化）解决的是这种偏离下的一个核心问题：为什么所有动作共享的平均奖励，会变成一股额外的错误更新方向？

> **一句话主线**：SC 里的 **score**（分数函数）指的是对数概率对参数的梯度 $\nabla_\theta\log p_\theta$。它在 trainer 自己的分布 $p_\theta$ 下平均为零，但在 sampler 的分布 $q$ 下不再为零。SC 在每个固定前缀上减掉这个非零均值，从而消掉由公共奖励带来的**漂移（drift）**；但它只恢复“零均值 / 基线不变性”，并不能凭空把所有 off-policy 偏差都变成零。

本文综合原论文、作者参考实现与社区解读，按「**为什么会漂移 → SC 减什么、怎么反向传播 → 数字手算与交互实验 → 与重要性采样组合 → 工程近似与代码 → 验证边界与来源**」的顺序完整展开。

> **全部配图速览**：本篇的 10 张精简公式卡片与 2 张原创机制图分散在各章节中，也可以集中浏览与连续翻页 → [查看全部 12 张配图（公式卡片 + 机制图） ↗](../assets/score-centering/gallery.html)

![卡片 01/10 · Score Centering 怎么把漂移减掉？ | 专题图解封面：用四组图案一图串联 Mismatch（双引擎差异）、Drift（公共奖励漂移）、Centering（拉回零均值）与 TIS / Top-k 近似。](assets/score-centering/cards/card-01.jpg)

## 第 1 章 · 两个引擎，两个分布

### 1.1 谁生成 token，谁计算梯度？

固定一个已经生成好的上下文前缀 $h_t=(x,y_{<t})$（$x$ 是 prompt，$y_{<t}$ 是此前已生成的 token）。下文用 $\mathcal V$ 表示词表，$v\in\mathcal V$ 表示词表里的任意候选 token，并省略条件 $h_t$——**全文所有对 $v$ 的词表求和，都发生在同一个固定前缀上**。

| 符号 | 中文含义 | 反向传播时怎么处理 |
| --- | --- | --- |
| $q(v)$ | **sampler** 当时实际用于采样的分布（行为分布，behavior policy） | 已记录的历史数据，**冻结**（不求导） |
| $p_\theta(v)$ | **trainer** 当前参数 $\theta$ 重新前向算出的分布（目标分布） | 对模型参数 $\theta$ **求导** |
| $a\sim q$ | 这一步真正被抽中、进入轨迹的 token | 离散采样结果，**冻结** |
| $A$（或 $A(a)$） | 当前样本分到的**优势**（advantage）或奖励信号 | 在策略（actor）更新里**冻结** |
| $s_\theta(v)$ | trainer 对 token $v$ 的 **score（分数函数）**，即 $\nabla_\theta\log p_\theta(v)$ | 与参数 $\theta$ 同维度的梯度向量 |
| $\operatorname{sg}(\cdot)$ | **stop-gradient（停止梯度）**，等价于 PyTorch 的 `.detach()` | 前向保留数值，反向导数为 $0$ |

> **工程提醒**：精度、kernel 规约顺序、MoE 路由、采样截断（top-k / top-p）或异步旧权重，都会让 $q\ne p_\theta$。实现前必须确认日志里存下的 logprob（对数概率）究竟来自 sampler 的 $q$ 还是 trainer 重算的分布。[verl 机制说明](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)

![图 1 · 从采样到参数更新 | 本站原创机制图。SC 的词表期望发生在同一前缀的行为分布 q 上，不是跨 batch 的奖励平均。](assets/score-centering/flow.svg)

![卡片 02/10 · 一张卡认全所有符号 | 汇总 Sampler q、Trainer p_θ、Score s_θ、stop-gradient 及 on/off-policy、mismatch、drift 定义。](assets/score-centering/cards/card-02.jpg)

### 1.2 On-policy 时，score 为什么天然零均值？

当采样分布与训练分布完全一致（$q=p_\theta$，称为 **on-policy / 同策略**）时，score 满足一条非常基础的恒等式：

**式 1 · score 的定义与 on-policy 零均值**

$$
\begin{aligned}
s_\theta(v)&=\nabla_\theta\log p_\theta(v),\\
\mathbb E_{v\sim p_\theta}[s_\theta(v)]
&=\sum_v\nabla_\theta p_\theta(v)=0.
\end{aligned}
$$

- **式 1 是干什么用的**：它说明“用哪个方向拉高选中 token 的概率，按模型自己的概率加权平均后必然互相抵消”。推导只用了一步链式法则：$p_\theta(v)\nabla_\theta\log p_\theta(v)=\nabla_\theta p_\theta(v)$；而所有候选 token 的概率之和恒等于常数 $1$，常数求导必为 $0$。
- **注意**：单个 token 的 score $s_\theta(v)$ 并不为零；零均值指的是按 **同一个 trainer 分布 $p_\theta$** 对整个词表加权后的总和为零。

有了式 1，标准策略梯度（用奖励 $R$ 驱动参数更新，且 $R$ 不直接依赖 $\theta$）就具备**基线不变性（baseline invariance）**：

**式 2 · 策略梯度与 baseline 不变性**

$$
\begin{aligned}
\nabla_\theta\mathbb E_{p_\theta}[R]
&=\mathbb E_{p_\theta}[R\,s_\theta],\\
\mathbb E_{p_\theta}[(R-b)s_\theta]
&=\mathbb E_{p_\theta}[R\,s_\theta].
\end{aligned}
$$

- **式 2 是干什么用的**：这里的 $b$ 叫 **baseline（基线）**，只要它只依赖当前前缀、不依赖这一步具体选了哪个动作，减去 $b$ 后多出来的项 $-b\,\mathbb E_{p_\theta}[s_\theta]$ 恰好为 $0$。换句话说，**把所有动作的奖励整体加 5，不该改变“谁比谁更好”所决定的期望更新方向**。这条性质完全依赖式 1。

![卡片 03/10 · 为什么 On-policy 天然零均值？ | 总概率恒为 1 推出零均值与 baseline 不变性：所有奖励同加 +5 不改变期望更新方向。](assets/score-centering/cards/card-03.jpg)

## 第 2 章 · 训推不一致（mismatch）怎样变成漂移（drift）？

### 2.1 换了采样分布，零均值就不再成立

一旦进入 off-policy 场景：动作改由 sampler 的 $q$ 抽样，但 trainer 依然用自己的 $p_\theta$ 计算 $s_\theta(v)$。此时，score 在实际采样分布 $q$ 下的期望记为 $m_q$：

**式 3 · 行为分布下的平均 score（漂移方向）**

$$
m_q=\mathbb E_{v\sim q}[s_\theta(v)]
=\sum_v q(v)\nabla_\theta\log p_\theta(v).
$$

- **式 3 是干什么用的**：$m_q$ 度量了“在当前前缀上，因为用 $q$ 替代了 $p_\theta$ 来加权，score 整体歪向了哪个参数方向”。原本按 $p_\theta$ 加权能抵消的正负梯度，换成 $q$ 加权后一般抵消不掉，$m_q\ne 0$。
- **两词直觉**：设词表只有 A、B 两个 token，trainer 概率 $p_\theta=(0.7,0.3)$，对 A 的打分（logit）求导得 score 为 $(0.3,-0.7)$。按 $p_\theta$ 加权均值为 $0$；若 sampler 实际概率是 $q=(0.8,0.2)$，均值立刻变成 $0.8\times 0.3+0.2\times(-0.7)=+0.1\ne 0$。

现在看这会导致什么后果。记当前前缀下的条件平均优势为 $\mu_A=\mathbb E_q[A]$，把不做任何修正的普通策略梯度 $g_{\rm naive}=\mathbb E_q[A\,s_\theta]$，按概率论里的协方差恒等式 $\operatorname{Cov}_q(A,s_\theta)=\mathbb E_q[(A-\mu_A)(s_\theta-m_q)]=\mathbb E_q[A\,s_\theta]-\mu_A m_q$ 拆成两项：

**式 4 · 有效信号与漂移的分解**

$$
\begin{aligned}
g_{\rm naive}&=\mathbb E_q[A\,s_\theta],\\
\mu_A&=\mathbb E_q[A],\\
g_{\rm naive}
&=\operatorname{Cov}_q(A,s_\theta)+\mu_A m_q.
\end{aligned}
$$

- **式 4 是干什么用的**：它把普通梯度一分为二——
  1. **信号项 $\operatorname{Cov}_q(A,s_\theta)$**：只看“哪些动作比平均更好”与梯度方向的配合，对奖励整体加减常数完全免疫；
  2. **漂移项（drift）$\mu_A m_q$**：把当前前缀上的平均优势 $\mu_A$，乘上了训推差异方向 $m_q$。
- **为什么危险**：如果所有动作的优势一起加一个常数 $c$，没有新增任何“谁更好”的信息，普通更新却会凭空多出 $c\,m_q$。此外，固定 $q$ 时，由 KL 散度 $D_{\rm KL}(q\|p_\theta)=\sum_v q(v)\log\frac{q(v)}{p_\theta(v)}$ 对 $\theta$ 求导可知 $m_q=-\nabla_\theta D_{\rm KL}(q\|p_\theta)$——当 $\mu_A>0$ 时它在把 trainer 拉向 sampler；当 $\mu_A<0$ 时方向反而推离 sampler，造成训练振荡。

### 2.2 GRPO 已经减过组均值，为什么还不够？

**GRPO**（Group Relative Policy Optimization）会对同一道题的多条回答做组内奖励标准化，让整组回答的优势之和为 $0$。但这并不能替代 SC：

1. 回答生成到中间时，每条轨迹的前缀 $h_i$ 已经各不相同，整组平均为 $0$，不保证**每个具体前缀上的条件平均优势 $\mu_A(h_i)$** 为 $0$；
2. 不同前缀的漂移方向 $m_q(h_i)$ 也各不相同，$\sum_i A_i=0$ 推不出 $\sum_i A_i m_q(h_i)=0$（加上 token mask、长度加权后更是如此）。

| 做法 | 减掉 / 修正什么 | 发生在哪个维度 |
| --- | --- | --- |
| 奖励 / 优势中心化（如 GRPO 组均值） | 奖励或优势的 baseline | 同一题的多条回答组或价值函数 |
| **Score Centering（SC）** | trainer score 在 $q$ 下的期望 $m_q$ | **每一个固定前缀的候选词表 $\mathcal V$** |
| 重要性采样（IS） | 用概率比 $p_\theta/q$ 重新加权 | 把样本分布从 $q$ 换算回 $p_\theta$ |

这也是社区多篇解读共同强调的层次区别。[知乎推导](https://zhuanlan.zhihu.com/p/2091906093547111412)、[小红书图解](https://www.xiaohongshu.com/explore/6afeea1c000000001603cad1)

![卡片 04/10 · 换了分布 q，漂移怎么来？ | 拆解普通梯度为「纯相对信号 + 漂移」，配两词手算例与 GRPO 组均值为何不够。](assets/score-centering/cards/card-04.jpg)

## 第 3 章 · SC 怎么减、反向传播怎么走？

### 3.1 核心定义：把 score 拉回零均值

既然在采样分布 $q$ 下，score 的期望偏到了 $m_q$，SC 的做法非常直接：对这一步实际采出的 token $a\sim q$，把它的 score $s_\theta(a)$ 减掉词表均值 $m_q$，得到中心化后的分数函数 $\widetilde s_\theta(a)$：

**式 5 · 中心化 score（centered score）**

$$
\begin{aligned}
\widetilde s_\theta(a)&=s_\theta(a)-m_q,\\
\mathbb E_{a\sim q}[\widetilde s_\theta(a)]&=0,\\
g_{\rm SC}&=\mathbb E_q[A\,\widetilde s_\theta]
=\operatorname{Cov}_q(A,s_\theta).
\end{aligned}
$$

- **式 5 是干什么用的**：强制恢复 $\mathbb E_q[\widetilde s_\theta]=0$，把式 4 里的漂移项 $\mu_A m_q$ 精准清零，只留下纯信号项 $\operatorname{Cov}_q(A,s_\theta)$。固定前缀后，不管这次具体抽中哪个 token $a$，要减掉的中心 $m_q=\sum_v q(v)s_\theta(v)$ 都是同一个词表期望。

### 3.2 反向传播的真相：切到 logits 空间 + 链式法则

直接看参数空间的 $\nabla_\theta\log p_\theta(a)$ 比较抽象，也是最容易对“反向传播怎么走”产生困惑的地方。把计算图在**最后一层线性输出**（logits 向量 $z_\theta\in\mathbb R^{|\mathcal V|}$）处切开，一切就会非常清楚：

- 设 $p_\theta=\operatorname{softmax}(z_\theta)$，$e_a$ 是实采 token $a$ 的 **one-hot 向量**（只在位置 $a$ 为 $1$，其余为 $0$）。
- 设 $J_\theta=\frac{\partial z_\theta}{\partial \theta}$ 是 trainer 网络把参数 $\theta$ 映射到 logits $z_\theta$ 的**雅可比矩阵（Jacobian）**。

由 softmax 求导公式 $\nabla_z\log p_\theta(a)=e_a-p_\theta$ 与链式法则，参数梯度就是把 logits 梯度通过 trainer 的网络回传回去：

**式 6 · 链式法则与 logits 空间的中心化**

$$
\begin{aligned}
s_\theta(a)&=J_\theta^\top(e_a-p_\theta),\qquad J_\theta=\frac{\partial z_\theta}{\partial\theta},\\
\widetilde s_z(a)&=(e_a-p_\theta)-(q-p_\theta)=e_a-q,\\
\widetilde s_\theta(a)&=J_\theta^\top(e_a-q).
\end{aligned}
$$

- **式 6 是干什么用的**：它一次性讲清两件最容易混淆的事——
  1. **为什么 $p_\theta$ 消掉了？** 在 logits 层，普通 score 是 $e_a-p_\theta$（以 trainer 分布 $p_\theta$ 为中心）；按 $q$ 求期望得到漂移 $q-p_\theta$；两者相减，$p_\theta$ 在 softmax 输出端刚好抵消，中心化后的 logits 梯度 $\widetilde s_z(a)=e_a-q$（改以 sampler 分布 $q$ 为中心，期望 $q-q=0$）。
  2. **反向传播到底走哪边？** $p_\theta$ 只是在 softmax 层的梯度表达式里抵消了，最终参数梯度 $\widetilde s_\theta(a)=J_\theta^\top(e_a-q)$ **仍然通过 trainer 自己的前向计算图（$J_\theta^\top$）回传到参数 $\theta$**；sampler 的 $q$ 全程只是冻结的常数权重，绝不会对 sampler 做反向传播。

![图 2 · 两个中心的差 | 本站原创图解。普通 score 在 logits 空间以 p 为中心，样本却来自 q；减去 q−p 后得到 eₐ−q，再经 trainer 的 Jacobian 回传到参数 θ。](assets/score-centering/centers.svg)

![卡片 05/10 · p 消掉了，反向传播走哪？ | 用链式法则与流程图说明：eₐ − q 通过 Trainer 的 Jacobian J_θᵀ 回传更新 θ，q 全程冻结。](assets/score-centering/cards/card-05.jpg)

### 3.3 落地为一个标量 loss：一次 backward 就够了

实际训练时不可能显式构造巨大的 Jacobian 矩阵 $J_\theta$。利用自动微分（autograd），只要构造一个标量**代理损失（surrogate loss）**，调用一次 `loss.backward()` 就能自动算出正确梯度。

> **正负号约定**：前面写的 $g_{\rm naive}, g_{\rm SC}$ 是最大化回报的**梯度上升方向**；而 PyTorch 优化器默认做**梯度下降（最小化 loss）**，因此代理损失 $\ell_{\rm SC}$ 前面带负号，满足 $-\nabla_\theta \ell_{\rm SC} = A\,\widetilde s_\theta(a)$。

**式 7 · 完整词表的 SC 可微代理损失**

$$
\ell_{\rm SC}
=-\operatorname{sg}(A)
\left[\log p_\theta(a)
-\sum_v\operatorname{sg}(q(v))\log p_\theta(v)\right].
$$

- **逐项核对反向传播**：对式 7 关于 $\theta$ 求导时，$\operatorname{sg}(A)$ 和 $\operatorname{sg}(q(v))$ 都不求导，只有两处 $\log p_\theta(\cdot)$ 对 $\theta$ 求导，直接得到 $-\nabla_\theta\ell_{\rm SC} = A\bigl[\nabla_\theta\log p_\theta(a) - \sum_v q(v)\nabla_\theta\log p_\theta(v)\bigr] = A\bigl(s_\theta(a)-m_q\bigr)$。
- **最常见的实现坑（千万别 detach 错位置）**：
  - 括号里第二项的权重 $q(v)$ **必须冻结**，但 $\log p_\theta(v)$ **必须保留梯度**；如果手滑把整个中心标量 $\sum_v q(v)\log p_\theta(v)$ 一起 `.detach()` 了，它对 $\theta$ 的导数就变成 $0$，SC 修正会彻底失效。
  - **区分梯度和 loss 数值**：即使 $p_\theta=q$（完全 on-policy），第二项 $-\sum_v q(v)\log p_\theta(v)$ 的**梯度**为 $0$，但它的**数值**等于分布的熵 $H(q)>0$，所以日志里看到的 loss 数值不会是 $0$，这是正常现象。

另外，对于**不带额外权重、且 $q$ 归一化（$\sum_v q(v)=1$）的纯 SC**，把 $\log p_\theta(v)=z_\theta(v)-\log Z_\theta$（其中 $\log Z_\theta=\log\sum_u e^{z_\theta(u)}$ 是 log-softmax 的归一化常数）代入式 7，两个 $\log Z_\theta$ 会自动抵消：

**式 8 · 纯 SC 的 logit 等价形式**

$$
\log p_\theta(a)-\sum_v q(v)\log p_\theta(v)
=z_\theta(a)-\sum_v q(v)z_\theta(v).
$$

- **式 8 是干什么用的**：直接看右边对 $z_\theta$ 求导就是 $e_a-q$，与式 6 完全一致，也说明纯 SC 配合采样估计（第 6.2 节）时甚至可以绕开全词表 softmax。不过一旦需要计算额外 KL、重要性采样比或带权重 SC（见第 5.2 节），归一化常数不再抵消，仍需要 $\log p_\theta$。

![卡片 06/10 · 一个标量 Loss 搞定反传 | 对照式 7 代理损失与式 8 logit 等价形式，标红「千万别把中心项整个 .detach()」的实现坑。](assets/score-centering/cards/card-06.jpg)

## 第 4 章 · 用数字看见漂移

### 4.1 三个 token，一次手算

固定同一个前缀，设词表只有 3 个 token，人为给定如下分布与优势（后文简称 $p=p_\theta$）：

**式 9 · 教学输入**

$$
p=(0.5,0.3,0.2),\quad
q=(0.7,0.2,0.1),\quad
A=(1,0,-1).
$$

按式 6 在 logits 空间计算：
- 漂移方向 $m_q = q - p = (0.2,\ -0.1,\ -0.1)$；
- 条件平均优势 $\mu_A = 0.7\times 1 + 0.2\times 0 + 0.1\times(-1) = 0.6$；
- 记 $\odot$ 为向量逐元素相乘，由 $\mathbb E_q[A(e_a-p)] = q\odot A - \mu_A p$ 与 $\mathbb E_q[A(e_a-q)] = q\odot A - \mu_A q$，立得：

**式 10 · 普通更新与 SC 更新的数值结果**

$$
\begin{aligned}
g_{\rm naive}
&=q\odot A-\mu_A p=(0.40,-0.18,-0.22),\\
g_{\rm SC}
&=q\odot A-\mu_A q=(0.28,-0.12,-0.16).
\end{aligned}
$$

顺手对比**完整、未裁剪的重要性采样（IS）**：把分布完全换回 $p$ 下，$\mathbb E_p[A]=0.5\times 1+0.3\times 0+0.2\times(-1)=0.3$，得 $g_{\rm IS}=p\odot A-\mathbb E_p[A]\,p=(0.35,-0.09,-0.26)$。可以看到：**$g_{\rm SC} \ne g_{\rm IS}$**，因为 SC 算的是 $q$ 下的协方差，而 IS 算的是 $p$ 下的协方差。

| 方法 | 原始优势 $A=(1,0,-1)$ | 所有优势同时加 5：$A=(6,5,4)$ | 常数优势 $A=(c,c,c)$（诊断测试） |
| --- | --- | --- | --- |
| 普通更新 $g_{\rm naive}$ | $(0.40,-0.18,-0.22)$ | $(1.40,-0.68,-0.72)$（多出 $5m_q$ 漂移） | $c\,m_q \ne 0$（纯漂移） |
| 精确 SC $g_{\rm SC}$ | $(0.28,-0.12,-0.16)$ | **不变** | **期望为 $0$** |
| 完整 IS $g_{\rm IS}$ | $(0.35,-0.09,-0.26)$ | **不变** | **期望为 $0$** |

> **实用诊断法**：把所有动作的奖励设为同一个常数 $A\equiv c$（抹掉所有相对优劣），若多次重复的期望更新仍显著偏离 $0$，就说明实现里残留了 drift（注意：有限 batch 的随机波动仍在，诊断要看多次平均而非单步范数）。

![卡片 07/10 · 用数字看见漂移消失 | 三词手算对比普通更新、SC 与完整 IS 在全体 +5 与常数奖励下的表现。](assets/score-centering/cards/card-07.jpg)

### 4.2 两个 token，自己拖动看看

下面的交互实验把词表缩成两个 token（固定奖励差为 2）。你可以拖动 $p(A)$、$q(A)$ 和公共奖励偏移，实时观察普通更新、精确 SC 和完整 IS 对 **A 的 logit** 的期望上升方向。这是精确枚举的教学模型，不是大模型训练曲线。

[打开双 token 漂移实验 ↗](../assets/score-centering/lab.html)

动手试三条现象：拖动公共偏移时，只有普通更新在乱跑，SC 与 IS 纹丝不动；当 $p=q$ 时三者完全重合；当 $p\ne q$ 时 SC 与 IS 数值不同。

## 第 5 章 · 和重要性采样（IS）组合：先加权，再中心化

### 5.1 IS 与 SC 修正的是不同对象

在**固定前缀、且 sampler 覆盖所有需要评估的 token**（即支撑集 support 满足条件）时，**重要性采样**（Importance Sampling, IS）通过给每个样本乘上概率比 $r(v)=p_\theta(v)/q(v)$，把 $q$ 下的期望无偏换算回 $p_\theta$ 下：

**式 11 · IS 与 SC 的目标对比**

$$
\begin{aligned}
g_{\rm IS}&=\mathbb E_q[rA s_\theta]=\mathbb E_p[A s_\theta],\\
g_{\rm SC}&=\operatorname{Cov}_q(A,s_\theta).
\end{aligned}
$$

- **各自的短板**：极小的 $q(v)$ 会让 $r(v)=p_\theta(v)/q(v)$ 爆炸，工程上常做上限裁剪（**TIS，Truncated Importance Sampling，截断重要性采样**）或极端值屏蔽（**MIS，Masked Importance Sampling**）。但权重一旦被裁剪或屏蔽，期望不再精确回到 $p_\theta$，零均值性质又会被破坏——此时正需要 SC 来兜底。
- **范围提醒**：严格把整条回答的分布换回 $p_\theta$ 需要整条序列的连乘概率比；单步 token 权重只修正当前步，不自动修正前面前缀的分布。本章公式均限定在固定前缀。

### 5.2 裁剪后，中心必须换成“加权 score 的期望”

以带上限 $c_{\rm max}$ 的截断权重 $w(v)=\min(r(v),c_{\rm max})$ 为例。**正确顺序是“先乘权重，再求中心”**——定义加权后的 score 为 $w(v)s_\theta(v)$，再减掉它在 $q$ 下的期望 $m_w$，得到中心化后的加权 score $\widetilde u(a)$：

**式 12 · 与截断权重组合（TIS + SC）**

$$
\begin{aligned}
m_w&=\sum_v q(v)w(v)s_\theta(v),\\
\widetilde u(a)&=w(a)s_\theta(a)-m_w,\\
\mathbb E_q[\widetilde u(a)]&=0.
\end{aligned}
$$

- **常见误区**：不能顺手写成 $w(a)[s_\theta(a)-m_q]$。因为 $\mathbb E_q[w(a)m_q]=(\sum_v q(v)w(v))m_q$ 一般不等于 $\mathbb E_q[w(a)s_\theta(a)]=m_w$，先中心化再乘权重通常无法恢复零均值。

把式 12 写成单次反向传播的可微代理损失（所有权重 $A, w, q$ 均冻结，仅 $\log p_\theta$ 可微）：

**式 13 · 加权 SC 的可微代理损失**

$$
\ell_{w{\rm SC}}
=-\operatorname{sg}(A)
\left[\operatorname{sg}(w(a))\log p_\theta(a)
-\sum_v\operatorname{sg}(q(v)w(v))\log p_\theta(v)\right].
$$

- **两个细节**：
  1. 当权重不裁剪（$w=p_\theta/q$ 且支撑集完整）时，$q(v)w(v)=p_\theta(v)$，所以 $m_w=\sum_v p_\theta(v)s_\theta(v)=0$——精确 IS 自动零均值；一旦裁剪/屏蔽导致 $q w \ne p_\theta$，式 13 就能把残余漂移重新消掉。[作者实现与组合约定](https://github.com/martin-marek/score-centering)
  2. 因为裁剪后 $\sum_v q(v)w(v)\ne 1$，式 8 里的 $\log Z_\theta$ 抵消不再成立，所以加权 SC 必须用 $\log p_\theta$ 而不能直接换成裸 logits $z_\theta$。

### 5.3 PPO 里的“旧策略”不一定就是行为策略

实际 RL 训练框架里经常同时存在**三份概率**：rollout 时 sampler 真正采样用的 $q$、训练阶段开始时 trainer 重算的旧策略 $p_{\rm old}$、以及正在被梯度更新的 $p_\theta$：

**式 14 · 两个概率比的分工**

$$
\frac{p_\theta}{q}
=\frac{p_\theta}{p_{\rm old}}\,
 \frac{p_{\rm old}}{q}.
$$

前一项 $p_\theta/p_{\rm old}$ 刻画同一批数据做多步梯度更新时的策略移动（PPO 裁剪的对象），后一项 $p_{\rm old}/q$ 刻画训推引擎之间的差异。接入 SC 前必须先核对框架走的是两策略还是三策略路径（例如 verl 中的 decoupled / bypass 路径），以及 mask 和权重语义，不能把式 7 当成通用一行补丁直接贴进任意 PPO 分支。

![卡片 08/10 · 先加权，再中心化 | TIS + SC 的正确顺序、可微代理损失，以及工程里三份概率两个 ratio 的拆解。](assets/score-centering/cards/card-08.jpg)

## 第 6 章 · 真正的工程难点：怎样拿到中心？

### 6.1 四种拿中心的方案对比

精确计算 $m_q=\sum_v q(v)s_\theta(v)$ 需要 sampler 在每个前缀上存下整个词表的概率分布 $q$。以词表 $128{,}000$、单条回答 $32{,}768$ token 为例，仅一条回答的 FP32 概率表就约占 $128{,}000\times 32{,}768\times 4\text{ B}\approx\mathbf{15.6\text{ GiB}}$（还不算 batch 与激活）。因此工程上需要在显存/通信、方差和偏差之间权衡：

| 方案 | sampler 需要保存什么 | 中心估计的性质 | 主要代价 |
| --- | --- | --- | --- |
| **全词表** | 完整分布 $q$ | 固定前缀下精确枚举，无中心采样方差 | 显存、带宽与全词表计算开销大 |
| **alternative tokens** | 同前缀额外独立抽取的 $K$ 个对照 token | 中心估计无偏，但有蒙特卡洛方差 | 额外采样与 gather 索引 |
| **head + 真实 tail 采样** | top-k 头部概率 + 按真实尾部条件分布抽样 | 满足条件时无偏 | 推理引擎需支持按真实尾部抽样 |
| **top-k + trainer 补尾** | sampler 的 top-k 概率（隐含总尾质量） | 确定性近似，可能有尾部形状偏差 | 需评估 top-k 覆盖度与尾部差异 |

> 注：全词表精确枚举消除了**中心估计**的采样方差，但 rollout 与奖励本身的随机性依然存在；知乎社区中的全词表耗时占比属于特定系统与 workload，不能直接套用到其他模型。[全词表工程讨论](https://zhuanlan.zhihu.com/p/2096559408046257765)

### 6.2 Alternative tokens（蒙特卡洛抽样估计）

如果不存整个词表，可以在同一个前缀 $h_t$ 上，从同一采样分布 $q$ 中**额外独立抽取** $K$ 个对照 token $b_1,\dots,b_K\sim q$（不接入实际轨迹），用它们的平均 score 作为 $m_q$ 的**蒙特卡洛**（Monte Carlo）估计：

**式 15 · 中心的蒙特卡洛估计**

$$
\widehat m_q=\frac1K\sum_{k=1}^K s_\theta(b_k),\qquad
\mathbb E[\widehat m_q]=m_q.
$$

- **式 15 是干什么用的**：用少量额外采样点代替全词表求和，期望无偏，且天然适配式 8 的 logit 形式（只 gather 选中的 $1+K$ 个位置）。
- **两个绝对不能踩的坑**：
  1. **不能用主动作 $a$ 冒充唯一的 alternative token**：否则 $s_\theta(a)-s_\theta(a)=0$，把真正的学习信号一起抹掉了；$b_k$ 必须在给定前缀后与主动作 $a$ 及后续回报独立。
  2. **不能把同一 minibatch 里不同前缀的 token 混起来求平均**：$m_q$ 是**固定前缀下**的词表均值，跨前缀混算不等于同一个 $h_t$ 的中心。

### 6.3 Top-k 近似：尾部质量必须保留

实际推理引擎通常只容易返回每个前缀的 top-k 概率。令 $\mathcal H\subset\mathcal V$ 为 **sampler** 记录的 top-k 头部集合，$\mathcal T=\mathcal V\setminus\mathcal H$ 为其余 token 组成的**尾部集合**。

虽然看不到尾部里每个 token 的 $q(v)$，但我们**精确知道尾部的总概率质量**：
- sampler 的总尾质量 $Q_{\rm tail}=1-\sum_{v\in\mathcal H}q(v)$；
- trainer 在同一尾部集合上的总质量 $P_{\rm tail}=1-\sum_{v\in\mathcal H}p_\theta(v)$。

定义质量缩放系数 $\rho=Q_{\rm tail}/P_{\rm tail}$，用 trainer 在尾部里的相对比例去按总质量缩放填充未知的尾部概率，构造近似分布 $\widehat q$：

**式 16 · 头部保真，尾部按质量缩放**

$$
\widehat q(v)=
\begin{cases}
q(v),&v\in\mathcal H,\\
\rho p_\theta(v),&v\in\mathcal T,
\end{cases}
\qquad
\rho=\frac{Q_{\rm tail}}{P_{\rm tail}}.
$$

现在做一个非常漂亮的代数化简：把 $\sum_{v\in\mathcal V} p_\theta(v)s_\theta(v)=0$（式 1）拆成头部加尾部，得 $\sum_{v\in\mathcal T} p_\theta(v)s_\theta(v)=-\sum_{v\in\mathcal H} p_\theta(v)s_\theta(v)$。代回 $m_{\widehat q}=\sum_v \widehat q(v)s_\theta(v)$，尾部求和立刻折回头部：

**式 17 · 只用头部写出近似中心**

$$
m_{\widehat q}
=\sum_{v\in\mathcal H}
\bigl(q(v)-\rho p_\theta(v)\bigr)s_\theta(v).
$$

- **式 17 是干什么用的（以及反向传播怎么写）**：不需要遍历几十万个尾部 token，**只对 top-k 头部求和**就能算出包含尾部总质量的近似中心！实现反向传播时，把每个头部 token 的系数 $c_v=\operatorname{sg}\bigl(q(v)-\rho p_\theta(v)\bigr)$ 冻结，再在 surrogate 括号里减去 $\sum_{v\in\mathcal H} c_v \log p_\theta(v)$ 即可。**切忌**把 sampler 的 top-k 强行重新归一化到 $1$（那相当于假装 $Q_{\rm tail}=0$，会丢失尾部质量修正）。

那么这个近似的误差到底有多大？把 $m_{\widehat q}$ 减去真实中心 $m_q$（令 $p_{\mathcal T}$、$q_{\mathcal T}$ 分别是 trainer 与 sampler 限制在尾部集合 $\mathcal T$ 上的条件分布）：

**式 18 · Top-k 近似的残差（未观测到的尾部形状差异）**

$$
m_{\widehat q}-m_q
=Q_{\rm tail}
\left(\mathbb E_{p_{\mathcal T}}[s_\theta]
-\mathbb E_{q_{\mathcal T}}[s_\theta]\right).
$$

- **式 18 是干什么用的**：它告诉你两件事——第一，$\rho\ne 1$ 本身不是误差来源，恰恰是它在负责对齐尾部总质量；第二，真正残余的误差来自**尾部总质量 $Q_{\rm tail}$ 乘以两边在尾部内部的形状差异**。论文使用 top-128 只是特定实验配置，并非对所有模型都够用；当 $P_{\rm tail}$ 极小或存在零概率截断时，还需做数值稳定与支撑集审计。

![卡片 09/10 · 全词表太贵，怎么近似？ | 对比 Alternative tokens 蒙特卡洛估计与 Top-k 头部保真 + 尾部质量缩放及残差公式。](assets/score-centering/cards/card-09.jpg)

### 6.4 教学版 PyTorch：先把精确式写对

下面代码直接实现全词表的式 13（默认 `cap=None` 为纯 SC；传入 `cap` 时为 token-TIS + SC）。它是用于对照公式的教学实现，**不是可直接替换分布式框架 loss 的生产插件**。

~~~python
def sc_surrogate(logits, behavior_prob, token_ids, advantage,
                 response_mask, cap=None):
    # logits / behavior_prob: [B, T, V]; token_ids / response_mask: [B, T]
    # 前提：同一完整词表，behavior_prob > 0 且最后一维归一化。
    logp = logits.float().log_softmax(dim=-1)
    frozen_q = behavior_prob.detach().float()
    if cap is None:
        frozen_w = frozen_q.new_ones(frozen_q.shape)
    else:
        frozen_w = (logp.detach().exp() / frozen_q).clamp(max=cap)
    chosen_logp = logp.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    chosen_w = frozen_w.gather(-1, token_ids.unsqueeze(-1)).squeeze(-1)
    # 关键：frozen_q * frozen_w 冻结，但 logp 保留梯度，确保 backward 算出 -m_w
    differentiable_center = (frozen_q * frozen_w * logp).sum(dim=-1)
    per_token = -advantage.detach() * (
        chosen_w * chosen_logp - differentiable_center
    )
    active = response_mask.to(per_token.dtype)
    return (active * per_token).sum() / active.sum().clamp_min(1)
~~~

- **实现细节提醒**：若优势是每条回答一个标量，需先 reshape 为可广播的 `[B, 1]`；`response_mask` 仅覆盖真正生成的回答 token（padding、prompt 和环境 observation 按任务要求屏蔽）；此处按有效 token 平均，若改按回答平均会改变长短回答权重，不可混用。生产环境还需处理词表并行、真实 sampling support（注意：**保存 top-k 的 $k$** 与**采样截断 top-k** 是两个独立配置）、零概率与极小 $P_{\rm tail}$。

## 第 7 章 · 验证、实验结论与边界

### 7.1 三个层次的验证与本地核验脚本

| 层次 | 检查内容 | 能支撑什么结论 |
| --- | --- | --- |
| 数学与实现 | 零均值、常数平移不变、on-policy 退化、有限差分梯度、尾部残差 | 代码是否忠实实现了公式 |
| 训练控制变量 | 同一数据、算力预算、同步频率、采样与聚合口径 | 特定配置下的稳定性与训练收益 |
| 最终评测 | 未见测试集（held-out）、多随机种子、实际吞吐与显存成本 | 泛化效果与真实工程性价比 |

本笔记附带 [标准库数值核验脚本](../scripts/check-score-centering.py)（不依赖 PyTorch），可一键验证第 4 章三 token 算例、常数平移不变性、冻结权重的有限差分梯度，以及第 6.3 节的 top-k 尾部残差：

~~~sh
python3 scripts/check-score-centering.py
~~~

### 7.2 论文实验说了什么？

原论文在权重噪声、低精度量化与**策略陈旧**（staleness：异步训练中采样权重落后于当前训练权重）等受控设定下做了实验：在 30B MoE 数学训练（INT8 sampler + INT4 KV）配置中，SC 的训练准确率约 30%，TIS 约 12%——注意这是**特定设定下的训练准确率**，不能外推为通用 benchmark 提升或“全场景开销不到 1%”。在强 staleness 下，SC 与 TIS / MIS 组合的表现优于单独使用 SC。[原论文 §5–6](https://arxiv.org/html/2609.20807v1#S5)

### 7.3 四个必须保留的边界

1. **消掉 drift ≠ 拿到完整 on-policy 梯度**：SC 后仍是 $q$ 下的协方差；当策略严重陈旧（$q$ 与 $p_\theta$ 差距过大）时，仍需配合 IS、KL 正则或更高频的权重同步。
2. **减去固定中心 ≠ 梯度方差必然下降**：给定前缀，平移不改变 score 本身的方差（$\operatorname{Var}_q(s_\theta-m_q)=\operatorname{Var}_q(s_\theta)$）；乘上动作相关的 $A$ 后方差是否降低取决于具体分布，而用蒙特卡洛估计中心还会引入额外噪声。
3. **支撑集缺失不能靠中心化补回**：若采样时的 top-p / top-k 把某些 token 的 $q(v)$ 截成 $0$，连完整 IS 都无法恢复从未被采到的动作。
4. **后续延伸（RSC）**：2026 年 11 月的 **Regularized Score Centering（RSC）** 进一步指出“消掉漂移后，trainer 仍可能偏离 behavior policy 太远”，因此在 SC 基础上加入朝行为分布的反向 KL 正则，说明“去漂移”与“控距离”是两个互补目标。[RSC 原文](https://arxiv.org/abs/2611.21791)

## 第 8 章 · 来源、阅读路径与一分钟复述

### 8.1 参考来源（核对日期：2026-11-30）

**一手资料**
- [Martin Marek、Max Ryabinin：Score Centering Stabilizes Off-policy Reinforcement Learning（arXiv:2609.20807v1）](https://arxiv.org/abs/2609.20807v1)：核心机制、实验与局限。
- [作者参考仓库（martin-marek/score-centering）](https://github.com/martin-marek/score-centering)：top-k 残差与加权 IS 组合约定。
- [verl：Rollout Correction 文档](https://verl.readthedocs.io/en/latest/algo/rollout_corr.html)：三策略 / 两策略路径、support 对齐与实现边界。
- [Hao Bai 等：Regularized Score Centering（arXiv:2611.21791）](https://arxiv.org/abs/2611.21791)：SC 之后的分布距离约束延伸。

**社区解读（作为线索，公式与数字均已回一手资料核对）**

| 来源 | 作者 | 吸收的阅读重点 |
| --- | --- | --- |
| [Score Function Centering 白话推导](https://zhuanlan.zhihu.com/p/2091906093547111412) | 小天狼星不来客 · 知乎 | score 零均值、logit Jacobian 与 alternative tokens |
| [全词表 Score-Centering Is All You Need](https://zhuanlan.zhihu.com/p/2096559408046257765) | haotian · 知乎 | 全词表与 head/tail 的偏差、方差、通信取舍 |
| [从 RL 的训推不一致到 Score Centering](https://www.xiaohongshu.com/explore/6afeea1c000000001603cad1) | 一滩咸鱼 · 小红书 | 三种概率、两个 ratio、尾部缩放与先加权再中心化 |
| [近期大火：Score Centering 笔记](https://www.xiaohongshu.com/explore/6ae5afb00000000018027b89) | 学长学姐帮 · 小红书 | “漂移 + 信号”入口与组级 / 前缀级中心化区别 |

**站内关联阅读**：建议先看 [四种后训练 Loss](./llm-post-training-loss.html)，再读本篇第 1–5 章；涉及系统实现与数值一致性时继续读 [训练推理数值一致性与低精度 RL](./rl-infra-numerics.html) 和 [SAO](./sao.html)。

### 8.2 一分钟复述

LLM 的 rollout 来自 sampler 的 $q$，trainer 却按自己的 $p_\theta$ 计算对数概率梯度 $s_\theta$。这个 score 在 $p_\theta$ 下均值为 $0$，在 $q$ 下一般非零（$m_q\ne 0$），于是公共平均优势 $\mu_A$ 会乘上 $m_q$ 形成漂移。SC 在每个固定前缀上减去 $m_q$，在 logits 层把梯度中心从 $p_\theta$ 换成 $q$（$e_a-q$），再经由 trainer 自己的计算图回传到 $\theta$，从而恢复基线不变性。它可与 TIS 组合，但必须“先加权、再对加权 score 求中心”；工程上则需在全词表、alternative tokens（有采样方差）与 top-k 补尾（有尾部形状残差）之间权衡。

![卡片 10/10 · 四问三边界，记住就全懂 | 考前速查：四道高频易错问与三条必记适用边界。](assets/score-centering/cards/card-10.jpg)
