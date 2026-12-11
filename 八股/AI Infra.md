# 1. Self-Attention 机制

## Softmax

### 梯度传播

定义 Softmax 输出及归一化因子：

$$
p_i=\operatorname{softmax}(z_i)=\frac{e^{z_i}}{\sum_k e^{z_k}},\qquad S=\sum_k e^{z_k}
$$

对输入 $z_j$ 求偏导，使用商法则：

$$
\begin{aligned}
\frac{\partial p_i}{\partial z_j}
&=\frac{\frac{\partial e^{z_i}}{\partial z_j}S-e^{z_i}\frac{\partial S}{\partial z_j}}{S^2}\\
&=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}\\
&=\delta_{ij}p_i-p_ip_j\\
&=p_i(\delta_{ij}-p_j)
\end{aligned}
$$

其中，$\delta_{ij}$ 是 Kronecker delta：当 $i=j$ 时为 $1$，否则为 $0$。推导中使用了：

$$
\frac{\partial e^{z_i}}{\partial z_j}=\delta_{ij}e^{z_i},\qquad
\frac{\partial S}{\partial z_j}=e^{z_j}
$$

分情况来看：

- 当 $i=j$ 时，$\frac{\partial p_i}{\partial z_i}=p_i(1-p_i)$。
- 当 $i\ne j$ 时，$\frac{\partial p_i}{\partial z_j}=-p_ip_j$。

因此，Softmax 的 Jacobian 矩阵为：

$$
J=\operatorname{diag}(p)-pp^T
$$

### 为什么要除以 $\sqrt{d_k}$

Scaled Dot-Product Attention 的注意力分数为：

$$
z_{ij}=\frac{q_i\cdot k_j}{\sqrt{d_k}}
$$

其中 $d_k$ 是 Query 和 Key 的向量维度。

假设 $q_i$ 和 $k_j$ 的各个分量均值为 $0$、方差为 $1$，且分量相互独立，则点积为：

$$
q_i\cdot k_j=\sum_{l=1}^{d_k}q_{il}k_{jl}
$$

这是 $d_k$ 项随机变量之和，因此其方差约为 $d_k$，标准差约为 $\sqrt{d_k}$。$d_k$ 较大时，未经缩放的点积容易产生较大的数值差异，使 Softmax 输出趋于尖锐、进入饱和区。

Softmax 饱和时，梯度 $p_i(1-p_i)$ 或 $-p_ip_j$ 可能接近 $0$，使梯度传播变弱。除以 $\sqrt{d_k}$ 后，点积的方差约恢复为 $1$：

$$
\operatorname{Var}\left(\frac{q_i\cdot k_j}{\sqrt{d_k}}\right)
\approx\frac{d_k}{d_k}=1
$$

这样可以控制 Softmax 输入的尺度，缓解分布过度尖锐和梯度过小的问题，提升训练稳定性。

### Online Softmax

Online Softmax 可以分块、在线地计算 Softmax，不必一次性保存全部 logits。它尤其适合注意力计算，可减少中间结果的显存占用。

对 logits $x_1,\dots,x_n$，为避免指数溢出，先减去最大值：

$$
p_i=\frac{e^{x_i-m}}{\sum_j e^{x_j-m}},\qquad m=\max_j x_j
$$

将 logits 分块处理，并维护两个量：

- $m$：已处理 logits 的最大值。
- $l=\sum_i e^{x_i-m}$：以当前最大值 $m$ 为基准的指数和。

加入新块 $B$（块内 logits 为 $x_j$）时，先更新最大值：

$$
m'=\max\left(m,\max_{j\in B}x_j\right)
$$

再将旧块的指数和换算到新基准，并累加新块的贡献：

$$
l'=e^{m-m'}l+\sum_{j\in B}e^{x_j-m'}
$$

处理完所有块后，概率可由 $p_i=e^{x_i-m}/l$ 得到。计算过程只需维护最大值和指数和，无需保存全部指数项。

在 Attention 中，还需计算 Softmax 权重对 Value 的加权和。令 $o=\sum_i e^{x_i-m}v_i$，则加入新块时同步更新：

$$
o'=e^{m-m'}o+\sum_{j\in B}e^{x_j-m'}v_j
$$

所有块处理完后，注意力输出为 $o/l$。这样可以分块完成注意力计算，不必显式构造并存储完整的注意力权重矩阵。

### FlashAttention

FlashAttention 是一种 **IO-aware 的精确注意力算法**。它不改变标准 Attention 的数学结果，而是通过分块计算，减少 GPU 高带宽显存（HBM）与片上高速存储（SRAM）之间的数据读写。

标准 Attention 的计算为：

$$
O=\operatorname{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

直接实现通常会生成并保存 $N\times N$ 的注意力分数或概率矩阵。序列长度为 $N$ 时，这会产生 $O(N^2)$ 规模的中间存储和大量显存读写。

FlashAttention 将 $Q$、$K$、$V$ 切分成多个块。对每个 Query 块，它逐块读取 Key 和 Value，计算局部注意力分数，并使用 Online Softmax 更新运行中的最大值 $m$、归一化因子 $l$ 和加权输出累积量 $o$。全部 Key-Value 块处理完成后，得到该 Query 块的输出 $O=o/l$。

**主要收益**

- **降低显存占用：** 不必将完整的 $N\times N$ 注意力矩阵写入 HBM。
- **减少数据搬运：** 提高 GPU 计算效率；速度提升主要来自减少内存 I/O，而非降低注意力的 $O(N^2d)$ 算术复杂度。
- **节省反向传播存储：** 可根据保存的统计量重新计算部分中间结果，以计算换取显存，避免存储完整的注意力概率矩阵。

与近似注意力方法不同，FlashAttention 仍计算标准 Softmax Attention；其数值结果在浮点计算误差范围内与标准算法一致。它优化的是计算顺序和数据搬运方式。
