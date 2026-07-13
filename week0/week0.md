# 针对广告实习生入门文档的介绍内容开始补充学习：

## 本周学习内容：根据入门文档的内容：

复习补充了能力项前三项的内容，完成了文档中所提到的第一周最小行动清单（前四页，广告核心算法入门之前）（SQL取数已了解部分操作但未具体实际操作熟练）

补充了第一周范围内部分广告相关技术常识，如CTR、CVR、AUC、GAUC等内容，对召回、粗排、精排、重排有概念性的了解。

## 下周安排：学习广告核心算法入门

尽量尝试学吧，这边工期有一点点赶，我一有时间就学。

希望先从论文开始读起

---
## 最后面试问题：为什么CTR/CVR用Log Loss而非MSE(根据AI答案)

CTR/CVR 预估本质上是一个二分类概率预测问题。对于每一个样本，标签通常为：

$y \in \{0, 1\}$


模型输出概率：

$
\hat{p} = P(y=1 \mid x)
$

，其中 $x$ 表示用户特征、广告特征和上下文特征。

### 1. CTR/CVR 符合 Bernoulli 分布建模

点击/转化只有Yes/No两种结果，把标签 $y$ 看作服从 Bernoulli 分布：

$y \sim \text{Bernoulli}(p)$

其概率质量函数为：

$P(y \mid x) = p^y(1-p)^{1-y}$


所以对于单个样本，似然函数为：

$P(y \mid x) = p^y(1-p)^{1-y}$

，则有最大化似然：

$\max p^y(1-p)^{1-y}$

对似然函数先取对数再取负，得到negative log-likelihood：

$
\mathcal{L}_{\text{log}} 
= - \left[y\log p + (1-y)\log(1-p)\right] = \mathcal{L}_{\text{BCE}}
$

得出结论：这个Log loss 从 Bernoulli 分布的最大似然估计自然推导出来。

### 2. Log Loss 会强烈惩罚 confidently wrong 的预测

这个计算公式有一个重要特点：当模型非常自信但预测错误时，惩罚会非常大。

而广告系统中的 pCTR/pCVR 会直接进入排序和出价公式，如果概率预测严重偏离真实情况，就会直接影响广告排序、计费和收益。

### 3. Log Loss 更适合概率预估

CTR/CVR 模型最终输出的是概率，而不是连续数值回归结果。
而MSE只是把预测概率 $p$ 和标签 $y$ 当成两个连续数值来计算距离。
但 CTR/CVR 的目标不是普通数值拟合，而是希望模型输出一个可信的概率：

$$
p = P(y=1 \mid x)
$$

因此，Log Loss 更符合概率建模的目标。

### 4. 从梯度角度看，Log Loss 更适合 sigmoid 输出

CTR/CVR 模型通常最后输出一个 logit：
$
z
$

经过 sigmoid 函数得到概率：

$$
p = \sigma(z) = \frac{1}{1+e^{-z}}
$$

sigmoid 的导数为：

$$
\frac{\partial p}{\partial z}
= p(1-p)
$$

对于 Log Loss：

$$
\mathcal{L}_{\text{log}}
= - \left[y\log p + (1-y)\log(1-p)\right]
$$

对 logit $z$ 求导，可以得到：

$$
\frac{\partial \mathcal{L}_{\text{log}}}{\partial z}
= p - y
$$

这个梯度形式非常简洁，直接表示预测概率和真实标签之间的差距。

而如果使用 MSE：

$$
\mathcal{L}_{\text{MSE}} = \frac{1}{2}(p-y)^2
$$

对 $z$ 求导：

$$
\frac{\partial \mathcal{L}_{\text{MSE}}}{\partial z}
= (p-y)p(1-p)
$$

可以看到，MSE 的梯度中多了一个 sigmoid 导数项：

$$
p(1-p)
$$

当 $p$ 接近 0 或 1 时，$p(1-p)$ 会非常小，容易导致梯度变小，训练变慢。

因此，对于 sigmoid + 二分类任务，Log Loss 的优化性质通常比 MSE 更合适。

---

