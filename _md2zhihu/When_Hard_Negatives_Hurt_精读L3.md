# 【精读 L3】When Hard Negatives Hurt

---

## 基础信息

<table>
<tr class="odd">
<td><strong>标题</strong></td>
<td>When Hard Negatives Hurt: Bridging the Generative-Discriminative Gap in Hard Negative Synthesis for Retrieval</td>
</tr>
<tr class="even">
<td><strong>机构</strong></td>
<td>清华大学深圳研究生院、香港城市大学、华为技术（含诺亚方舟实验室）、南京大学、中山大学、香港科技大学</td>
</tr>
<tr class="odd">
<td><strong>会议</strong></td>
<td>KDD 2026，August 09–13, Jeju Island, Republic of Korea</td>
</tr>
<tr class="even">
<td><strong>DOI</strong></td>
<td>https://doi.org/10.1145/3770855.3818118</td>
</tr>
<tr class="odd">
<td><strong>代码</strong></td>
<td>https://github.com/mzhangzhicheng/CausalNeg</td>
</tr>
</table>

---

## Motivation

### 学术痛点

**Hard Negative Mining 的三大内在缺陷**：

1.  **多样性天花板**：负样本受语料库内容约束，语料中根本不存在的失败模式（如细粒度事实偏差、实体混淆、逻辑反转）根本无法被挖掘
1.  **无法定向控制**：Mining 靠检索分数筛选，"偶然的难度"（词汇重叠、主题相近）而非"有意为之的诊断性难度"——挖出来是因为分数高，不是因为测试了查询信息需求的特定方面
1.  **假阴性污染**：随着检索器迭代提升，最高分的"负样本"越来越多地是真正相关却未标注的文档，训练时把正样本推离查询，主动破坏决策边界

**LLM 生成负样本的新问题（本文发现）**：

-   朴素地把 LLM 生成的负样本混入对比训练，在 4 个基准上有 3 个性能下降，纯生成训练平均 NDCG@10 仅 1.71（vs 挖掘 64.65）
-   根本原因：**生成-判别差距（Generative-Discriminative Gap）**——LLM 生成优化"流畅合理的文本"，对比学习需要"在相关性决策边界处策略性违反相关性的文本"

### 工程落地痛点

-   迭代式 hard negative mining 需要反复用检索器重新检索全库，计算开销随模型更新线性增长
-   假阴性问题在实际部署中很难检测和过滤（无完整标注）
-   LLM 生成成本高，但朴素使用反而有害——投入了 API 费用却不能直接用，没有可靠的工程路径

---

## 前置假设

> **这些假设成立时方法才有效，最容易被忽略**


1.  **对比学习框架**：训练目标是 InfoNCE，负样本来自同一 batch 或显式构造的负样本池。若使用 listwise/pointwise 损失，QEM 的梯度设计需要重新考量
1.  **混合负样本池**：方法假设训练时同时存在挖掘负样本和生成负样本。如果只有一种来源，QEM 的来源平衡项失去意义
1.  **LLM 有足够的指令跟随能力**：CoT 三阶段流水线要求 LLM 能结构化输出 JSON、做 CoT 分解、执行风格约束生成，弱模型会导致流水线退化
1.  **语料库有足够参考文档**：Stage 3 需要从语料库中采样 top-3 挖掘负样本作为风格参考；若目标域语料稀少，风格迁移效果有限
1.  **来源指纹假设**：方法的核心逻辑是"生成文本与真实语料分布不同"。若未来 LLM 生成质量极高、与语料分布无法区分，QEM 的必要性会下降
1.  **单一基础模型**：全部实验在 Qwen3-0.6B 上验证，方法在更大编码器上的泛化性未验证

---

## Method

### 整体 Pipeline

![CausalNeg 框架概览](https://gitee.com/haroldhl/bed/raw/master-md2zhihu-asset/When_Hard_Negatives_Hurt_精读L3/d0a5fc5ffec2a5f3-e609a1a9729714a84b5e62ce9f0835eb24692b2b533e71e46779637f65d4422d.jpg)

```
输入：(query q, positive doc d+, corpus)
          │
          ▼
  ┌─────────────────────────────────────┐
  │   数据构建：CoT 引导反事实扰动          │
  │                                     │
  │  Stage 1: 相关性分解                  │
  │    LLM 输出 K 个信息需求 {r1,...,rK}   │
  │    每个需求：facet_type + content      │
  │                                     │
  │  Stage 2: 扰动策略选择               │
  │    对每个 critical 节点设计 2-3 种策略  │
  │    entity_shift / intent_drift /     │
  │    constraint_violation              │
  │                                     │
  │  Stage 3: 风格控制生成               │
  │    以 top-3 挖掘负样本为风格参考        │
  │    生成 d- (附 trace: 违反哪个需求)     │
  └─────────────────────────────────────┘
          │
          ▼
  ┌─────────────────────────────────────┐
  │   训练：查询视图熵最大化（QEM）         │
  │                                     │
  │  N_all = [N_mined; N_gen]           │
  │  q, N_mined → detach (不参与熵梯度)  │
  │  最大化 H(N_gen | q)                 │
  │  + 平衡 N_gen / N_all 聚合概率质量    │
  └─────────────────────────────────────┘
          │
          ▼
输出：检索编码器（在全部 4 个基准上最优）
```

### 核心创新模块一：CoT 引导反事实扰动

**形式化**：相关性 = 信息需求的合取

<img src="https://www.zhihu.com/equation?tex=%5Ctext%7BRel%7D%28q%2C%20d%29%20%3D%201%20%5Ciff%20%5Cbigwedge_%7Bk%3D1%7D%5E%7BK%7D%20%5Cphi_k%28d%2C%20r_k%29%20%3D%201%5C%5C" alt="\text{Rel}(q, d) = 1 \iff \bigwedge_{k=1}^{K} \phi_k(d, r_k) = 1\\" class="ee_img tr_noresize" eeimg="1">

**反事实负样本**：恰好违反 1 个需求，保留其余 K-1 个：

$$\exists! j: \quad \phi_j(d^-, r_j) = 0 ;\land; \forall k \neq j,; \phi_k(d^-, r_k) = 1$$

**单需求违反的意义**：

-   保证 K-1 个需求满足 → 维持主题接近性 → 确保难度
-   违反的需求可识别 → 可解释、可过滤、可调控难度等级
-   解释了朴素生成为何失败：没有显式的 R(q)，LLM 以不受控方式违反需求

**三类扰动策略**：

<table>
<tr class="header">
<th>策略</th>
<th>操作</th>
<th>示例</th>
</tr>
<tr class="odd">
<td>entity_shift</td>
<td>替换目标实体为相关但不正确的替代</td>
<td>正确酶 → 同族错误酶</td>
</tr>
<tr class="even">
<td>intent_drift</td>
<td>将焦点转移到相邻但不同的信息需求</td>
<td>描述功能 → 描述结构</td>
</tr>
<tr class="odd">
<td>constraint_violation</td>
<td>打破时间/空间/因果/数量约束</td>
<td>2019 年事件 → 描述 2017 年</td>
</tr>
</table>

### 核心创新模块二：查询视图熵最大化（QEM）

**理论基础**：来源依赖捷径 = 互信息 <img src="https://www.zhihu.com/equation?tex=I%28Z%3B%20s%28q%2C%20d%5E-%29%29%20%5Cgt%200" alt="I(Z; s(q, d^-)) \gt 0" class="ee_img tr_noresize" eeimg="1">，Z ∈ {mined, gen}

<img src="https://www.zhihu.com/equation?tex=I%28Z%3B%20s%28q%2Cd%5E-%29%29%20%3D%20H%28Z%29%20-%20H%28Z%7Cs%28q%2Cd%5E-%29%29%5C%5C" alt="I(Z; s(q,d^-)) = H(Z) - H(Z|s(q,d^-))\\" class="ee_img tr_noresize" eeimg="1">

抑制互信息 → 最大化 <img src="https://www.zhihu.com/equation?tex=H%28Z%7Cs%29" alt="H(Z|s)" class="ee_img tr_noresize" eeimg="1"> → 让来源身份无法从相似度分数预测

**完整损失**：

<img src="https://www.zhihu.com/equation?tex=%5Cmathcal%7BL%7D_%5Ctext%7Btotal%7D%20%3D%20%5Cmathcal%7BL%7D_%5Ctext%7BInfoNCE%7D%20%2B%20%5Clambda%20%5Ccdot%20%5Cmathcal%7BL%7D_%5Ctext%7Bentropy%7D%5C%5C" alt="\mathcal{L}_\text{total} = \mathcal{L}_\text{InfoNCE} + \lambda \cdot \mathcal{L}_\text{entropy}\\" class="ee_img tr_noresize" eeimg="1">

<img src="https://www.zhihu.com/equation?tex=%5Cmathcal%7BL%7D_%5Ctext%7Bentropy%7D%20%3D%20-%5Cmathcal%7BH%7D_%5Ctext%7Bgen%7D%20%2B%20%5Cmathcal%7BL%7D_%5Ctext%7Bbalance%7D%5C%5C" alt="\mathcal{L}_\text{entropy} = -\mathcal{H}_\text{gen} + \mathcal{L}_\text{balance}\\" class="ee_img tr_noresize" eeimg="1">

<img src="https://www.zhihu.com/equation?tex=%5Cmathcal%7BH%7D_%5Ctext%7Bgen%7D%20%3D%20-%5Csum_%7Bd%5E-%20%5Cin%20%5Cmathcal%7BN%7D_%5Ctext%7Bgen%7D%7D%20%5Ctilde%7Bp%7D_%7Bd%5E-%7D%20%5Clog%20%5Ctilde%7Bp%7D_%7Bd%5E-%7D%5C%5C" alt="\mathcal{H}_\text{gen} = -\sum_{d^- \in \mathcal{N}_\text{gen}} \tilde{p}_{d^-} \log \tilde{p}_{d^-}\\" class="ee_img tr_noresize" eeimg="1">

<img src="https://www.zhihu.com/equation?tex=%5Cmathcal%7BL%7D_%5Ctext%7Bbalance%7D%20%3D%20%5Cleft%28%5Csum_%7Bd%5E-%20%5Cin%20%5Cmathcal%7BN%7D_%5Ctext%7Bgen%7D%7D%20p_%7Bd%5E-%7D%20-%20%5Cfrac%7B%7C%5Cmathcal%7BN%7D_%5Ctext%7Bgen%7D%7C%7D%7B%7C%5Cmathcal%7BN%7D_%5Ctext%7Bmined%7D%7C%20%2B%20%7C%5Cmathcal%7BN%7D_%5Ctext%7Bgen%7D%7C%7D%5Cright%29%5E2%5C%5C" alt="\mathcal{L}_\text{balance} = \left(\sum_{d^- \in \mathcal{N}_\text{gen}} p_{d^-} - \frac{|\mathcal{N}_\text{gen}|}{|\mathcal{N}_\text{mined}| + |\mathcal{N}_\text{gen}|}\right)^2\\" class="ee_img tr_noresize" eeimg="1">

**关键设计：非对称梯度传播**

```python
# Algorithm 1 核心逻辑
q = detach(q)                          # 查询 encoder 不受熵梯度影响
N_m = detach(N_mined)                  # 挖掘负样本信号完全保留
N_all = concat([N_m, N_gen])
s = q @ N_all.T / tau_ent
p = softmax(s)
p_g = p[:, N_m:]                       # 只取生成负样本的概率
p_g_norm = p_g / p_g.sum()
H = -(p_g_norm * log(p_g_norm)).sum()
L_bal = (p_g.sum() - N_g/(N_m+N_g))^2
return -H + L_bal                       # 梯度只经生成负样本 embedding 反传
```

### 训练策略 & 输入输出范式

<table>
<tr class="header">
<th>项目</th>
<th>配置</th>
</tr>
<tr class="odd">
<td>基础模型</td>
<td>Qwen3-0.6B</td>
</tr>
<tr class="even">
<td>训练框架</td>
<td>Swift</td>
</tr>
<tr class="odd">
<td>InfoNCE 温度 τ</td>
<td>0.05</td>
</tr>
<tr class="even">
<td>熵温度 τ_ent</td>
<td>0.1</td>
</tr>
<tr class="odd">
<td>熵损失权重 λ</td>
<td>0.05（论文主表）/ 0.1（消融最优）</td>
</tr>
<tr class="even">
<td>挖掘负样本数/query</td>
<td>15（BM25）</td>
</tr>
<tr class="odd">
<td>生成负样本数/query</td>
<td>3（默认）/ 最多 10（扩展实验）</td>
</tr>
<tr class="even">
<td>Batch size</td>
<td>256（effective，8 卡）</td>
</tr>
<tr class="odd">
<td>最大序列长度</td>
<td>8192</td>
</tr>
<tr class="even">
<td>生成 LLM</td>
<td>强专有 LLM API（两次调用/query）</td>
</tr>
</table>

---

## 实验结论

### 基线公平性评估

**总体公平**，但有几点值得注意：

-   所有方法均基于相同训练数据来源（BGE-M3-Data），正样本和挖掘负样本配置统一
-   CausalNeg 使用"专有强 LLM API"生成数据，SyNeg 也使用相同 API，fair
-   **潜在不公平**：CausalNeg 的生成流水线需要两次 LLM 调用（vs SyNeg 一次），实际 API 开销是 SyNeg 的约 2 倍，但论文未对此做专门讨论

### 关键数字

**主结果（NDCG@10）**：

<table>
<tr class="header">
<th>方法</th>
<th>mMARCO-zh</th>
<th>HotpotQA</th>
<th>NQ</th>
<th>TQA</th>
<th>平均</th>
</tr>
<tr class="odd">
<td>Mined-only</td>
<td>68.82</td>
<td>55.88</td>
<td>77.15</td>
<td>56.75</td>
<td>64.65</td>
</tr>
<tr class="even">
<td>SyNeg（朴素混合）</td>
<td>69.31</td>
<td>55.39</td>
<td>74.33</td>
<td>53.16</td>
<td>63.05</td>
</tr>
<tr class="odd">
<td><strong>CausalNeg</strong></td>
<td><strong>71.78</strong></td>
<td><strong>57.23</strong></td>
<td><strong>78.17</strong></td>
<td><strong>59.02</strong></td>
<td><strong>66.55</strong></td>
</tr>
<tr class="even">
<td>Δ vs Mined-only</td>
<td>+2.96</td>
<td>+1.35</td>
<td>+1.02</td>
<td>+2.27</td>
<td><strong>+1.90</strong></td>
</tr>
<tr class="odd">
<td>Δ vs SyNeg</td>
<td>+2.47</td>
<td>+1.84</td>
<td>+3.84</td>
<td>+5.86</td>
<td><strong>+3.50</strong></td>
</tr>
</table>

**TQA 最具说明力**：SyNeg 比 Mined-only 差 3.59，CausalNeg 比 SyNeg 高 5.86——说明朴素混合会主动破坏性能，正确方法带来的增益是真实的。

**关键消融（TQA）**：

<table>
<tr class="header">
<th>配置</th>
<th>NDCG@10</th>
<th>增量解读</th>
</tr>
<tr class="odd">
<td>CausalNeg 完整</td>
<td>59.02</td>
<td>—</td>
</tr>
<tr class="even">
<td>w/o 熵损失</td>
<td>57.61</td>
<td>QEM 贡献 +1.41</td>
</tr>
<tr class="odd">
<td>w/o CoT 生成</td>
<td>57.11</td>
<td>CoT 贡献 +1.91</td>
</tr>
<tr class="even">
<td>Mined-only 基线</td>
<td>56.75</td>
<td>—</td>
</tr>
</table>

两个组件均不可缺，且效果互补而非重叠。

**嵌入质量对比（Vanilla vs CoT 生成）**：

<table>
<tr class="header">
<th>指标</th>
<th>朴素生成</th>
<th>CoT 生成</th>
<th>改善</th>
</tr>
<tr class="odd">
<td>纯簇比例</td>
<td>24%</td>
<td>3%</td>
<td>-87.5%</td>
</tr>
<tr class="even">
<td>与挖掘负样本相似度范围重叠</td>
<td>0.660</td>
<td>0.890</td>
<td>+34.8%</td>
</tr>
<tr class="odd">
<td>负样本内部多样性</td>
<td>0.321</td>
<td>0.512</td>
<td>+59.5%</td>
</tr>
</table>

### 适用场景

-   **最有效**：需要跨语言（中文 mMARCO）、多跳推理（HotpotQA）、事实 QA（NQ/TQA）的密集检索训练
-   **有限条件**：依赖强 LLM API，生成成本不可忽略（每 query 两次调用）
-   **扩展规律**：增广比例和生成数量均单调正向，资源充裕时可持续扩展

---

## 工程评估

### 算力开销

<table>
<tr class="header">
<th>阶段</th>
<th>开销</th>
</tr>
<tr class="odd">
<td>数据生成</td>
<td>强专有 LLM API × 2 次/query × ~10K queries/dataset = 约 20K API 调用/数据集</td>
</tr>
<tr class="even">
<td>训练</td>
<td>8 × 24GB 消费级 GPU，全参数微调，early stopping（patience 3 epoch）</td>
</tr>
<tr class="odd">
<td>推理</td>
<td>标准编码器推理，无额外开销</td>
</tr>
</table>

**结论**：训练阶段不增加推理开销；主要成本在**数据生成**的 LLM API 调用，是 SyNeg 的约 2 倍。

### 推理速度

方法**不影响推理**：CausalNeg 是训练时干预，最终产物是标准稠密检索编码器，推理和部署与标准模型完全相同。

### 数据需求

-   每个数据集约 10K 训练 query（BGE-M3-Data 子集）
-   每 query 需要：15 条 BM25 挖掘负样本 + 3 条 CoT 生成负样本（2 次 LLM 调用）
-   无需额外标注，正样本来自原始 QA 数据集

### 域泛化风险

<table>
<tr class="header">
<th>风险点</th>
<th>分析</th>
</tr>
<tr class="odd">
<td>生成风格依赖 LLM</td>
<td>不同 LLM 产生不同分布指纹，QEM 能抑制但不能完全消除</td>
</tr>
<tr class="even">
<td>Stage 3 风格参考有效性</td>
<td>稀疏语料库中参考文档质量低，风格约束退化</td>
</tr>
<tr class="odd">
<td>CoT 分解能力</td>
<td>低资源语言或高度专业领域，LLM 的需求分解质量会下降</td>
</tr>
<tr class="even">
<td>单模型验证</td>
<td>仅 Qwen3-0.6B，大模型上参数/温度需重新调优</td>
</tr>
</table>

---

## Limitation & 思考

### 论文自身局限

1.  **单一架构**：仅验证 Qwen3-0.6B，更大编码器上的效果未知；梯度动态（三阶段崩溃）是否在更强模型上同样存在？
1.  **生成成本**：2 次 LLM 调用/query，在长文档或大规模数据集场景成本显著
1.  **LLM 特定性**：分布伪影来自当前使用的 LLM 和提示策略，换 LLM 可能引入不同伪影，QEM 的泛化性未测
1.  **仅 InfoNCE**：QEM 的理论推导强绑定 softmax 形式的 InfoNCE，listwise/pairwise 损失下需要重新设计
1.  **Chain position 策略未充分探索**："Back" 策略（59.80）优于默认 "Front"（59.02），说明扰动节点的选择有优化空间，但未深入分析

### 我项目中可以怎么借鉴？存在哪些 gap？

**可借鉴**：

-   **CoT 分解思路**：任何对比学习任务，只要有"正样本为何满足条件"的结构化描述，都可以用同样方式设计反事实负样本
-   **非对称梯度传播**：混入合成数据时，只让合成数据的嵌入参与辅助损失的反传，是一个低成本、高收益的工程 trick
-   **来源互信息诊断**：训练时监控 <img src="https://www.zhihu.com/equation?tex=I%28Z%3B%20s%28q%2C%20d%5E-%29%29" alt="I(Z; s(q, d^-))" class="ee_img tr_noresize" eeimg="1"> 是发现数据质量问题的实用诊断工具

**存在的 gap**：

-   本文场景是**文本-文本检索**；多模态场景（图文、视频文本）的"来源指纹"更复杂，CoT 分解能否迁移不确定
-   方法假设 query 和正样本均已知，**无监督或弱监督场景**需要额外设计
-   生成成本在**低资源语言**或专业领域（医疗、法律）场景是瓶颈

---

## 对自动驾驶领域 / VLA 领域的借鉴意义

### VLA（Vision-Language-Action）模型训练

<table>
<tr class="header">
<th>CausalNeg 概念</th>
<th>VLA 类比</th>
</tr>
<tr class="odd">
<td>生成-判别差距</td>
<td>VLA 用 LLM 生成的驾驶指令 / 场景描述用于对比训练时，同样存在”生成文本流畅但不具备决策边界价值”的问题</td>
</tr>
<tr class="even">
<td>CoT 反事实扰动</td>
<td>对”为何这段场景视频对应这个驾驶决策”做结构化分解，然后扰动（换天气/换行人行为/换路口类型），生成边界负样本</td>
</tr>
<tr class="odd">
<td>来源依赖捷径</td>
<td>VLA 对比训练时混入仿真数据 vs 真实数据，模型可能学会”识别仿真风格”而非学语义——QEM 可直接移植</td>
</tr>
<tr class="even">
<td>非对称梯度</td>
<td>仿真数据 embedding 参与分布匹配辅助损失，真实数据梯度不受污染</td>
</tr>
</table>

### 自动驾驶场景理解 / 检索增强

-   **场景检索**：给定当前感知输入，从历史片段库检索相似场景，用于预测辅助。CoT 分解"当前场景满足哪些安全相关条件"，然后反事实扰动构造训练负样本（相似路口但天气不同、相似速度但行人意图不同）
-   **长尾场景增强**：语料库中罕见场景（极端天气、异常行人行为）无法挖掘，CoT 生成可以定向合成这类边界负样本，与本文解决"语料库覆盖不足"的问题直接对应

---

## 其他小技巧

1.  **HDBSCAN 纯簇率**作为生成数据质量的快速诊断指标——不需要人工标注，只需对所有文档嵌入聚类，统计"只含生成样本的纯簇"比例
1.  **TriMAP 可视化**（非 t-SNE）：在大规模嵌入可视化中比 t-SNE 更好地保留全局结构，适合诊断来源分布差异
1.  **Chain position = "Back"（后向节点）优于"Front"**：后向节点对应推理链末端的细粒度约束，违反后仍保持主题接近性，比违反前向宽泛需求产生更难的负样本——可作为 prompt 设计的通用指导
1.  **梯度贡献比（generated/mined per-negative weight）**：实时监控此指标可以检测训练中是否发生捷径崩溃；一旦比值<0.01 说明生成样本已失效
1.  **增广比例从 10% 开始就有收益**（+0.88 NDCG），资源有限时不必全量生成，可优先对难例 query 增广

---

## 待跟进文献

<table>
<tr class="header">
<th>文献</th>
<th>关联点</th>
</tr>
<tr class="odd">
<td>SyNeg [Li et al., 2024] arXiv:2412.17250</td>
<td>本文直接对比基线，朴素 LLM 生成硬负样本</td>
</tr>
<tr class="even">
<td>ANCE [Xiong et al., 2021] ICLR</td>
<td>迭代式 hard negative mining 经典方法</td>
</tr>
<tr class="odd">
<td>SimANS [Zhou et al., 2022] EMNLP</td>
<td>模糊负样本采样，接近决策边界的负样本采样策略</td>
</tr>
<tr class="even">
<td>TriSampler [Yang et al., 2024] AAAI</td>
<td>几何约束负样本采样，与本文形成对比</td>
</tr>
<tr class="odd">
<td>RocketQA [Qu et al., 2021] NAACL</td>
<td>假阴性处理的经典工作，与本文痛点直接相关</td>
</tr>
<tr class="even">
<td>Qwen3-Embedding [Zhang et al., 2025] arXiv:2506.05176</td>
<td>本文使用的基础编码器和评估框架</td>
</tr>
<tr class="odd">
<td>M3-Embedding / BGE-M3 [Chen et al., 2024] ACL</td>
<td>训练数据来源，多语言多功能嵌入</td>
</tr>
<tr class="even">
<td>Model Collapse [Shumailov et al., 2024] Nature</td>
<td>递归合成数据导致模型崩溃，本文相关背景</td>
</tr>
</table>

---

## 简要核心总结

**一句话**：LLM 生成的硬负样本有两个致命问题——内容质量差（不知道该违反哪个信息需求）和来源指纹（风格可被捷径识别）；CausalNeg 用 CoT 反事实扰动解决前者，用熵最大化训练干预解决后者，两个组件在数据和训练两个阶段分别介入、互相补充，最终在 4 个检索基准上一致超越 Mining-only 和朴素混合基线。



Reference:

