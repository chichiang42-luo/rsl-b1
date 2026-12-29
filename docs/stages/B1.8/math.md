# RSL v0.2 Stage B1.8 — 数学理论体系、纠偏证明与新机制推导

本文档建立 RSL v0.2 Stage B1.8 的完整数学基础，严格遵循“明确前提 → 严格结论 → 证明或反例 → 适用边界 → 实验核验映射”五段规范，并以 **【数学证明】**、**【实验事实】**、**【假设/推测】** 与 **【未验证】** 标明论断层级。

---

## 一、B1.7 历史定理的严格纠偏（详见 `B18/audit/math_corrections.md`）

### 命题 1（精确结构能量 Hessian 与 Gauss-Newton 局部近似）
- **前提**：设共享规律 $F_\phi \in C^2(\mathbb{R}_+)$，权重 $w_s > 0$，残差 $R_s(q) = F_\phi(s e^{-q}) - C_I(s)$，能量 $U_I(q) = \sum_{s \in S} w_s R_s(q)^2$，$q^*$ 为局部驻点（$U_I'(q^*) = 0$）。
- **结论【数学证明】**：
  $$U_I'(q) = 2 \sum_{s \in S} w_s R_s(q) R_s'(q), \qquad U_I''(q) = \underbrace{2 \sum_{s \in S} w_s (R_s'(q))^2}_{H_{\text{GN}}(q) \ge 0} + \underbrace{2 \sum_{s \in S} w_s R_s(q) R_s''(q)}_{H_{\text{res}}(q)}.$$
  1. B1.7 定理 1 仅保留 $H_{\text{GN}}(q)$，属于 **Gauss-Newton 曲率近似**，而非无条件成立的精确 Hessian；仅当 $\max_s |R_s(q^*)| \to 0$（理想零失配连续极限）时 $H_{\text{res}}(q^*) \to 0$。远离 $q^*$ 时 $U_I''(q)$ 甚至可为负（非凸区）。
  2. **批梯度非共线反例**：设批内样本 $i=1,2$ 的单样本梯度 $g_i = (q_{0,i} - q_i^*) \nabla_\theta q_{0,i}$ 相互正交且 $\|g_1\| = \|g_2\| > 0$，但曲率 $h_1 \ne h_2$（在 `[5, 24]` 实测 $h_{\max}/h_{\min} = 4.6\times$）。则直接结构批梯度 $\frac{1}{2}(h_1 g_1 + h_2 g_2)$ 与答案内化批梯度 $g_1 + g_2$ 的余弦为 $\frac{h_1 + h_2}{\sqrt{2(h_1^2 + h_2^2)}} < 1$（当 $h_1/h_2 = 4.6$ 时夹角达 $32.7^\circ$）。故“逐样本近似共线”不能在数学上推出“整体批梯度严格共线”。
- **适用边界与实证核验**：在 B1.7 CNN Base seed 42 真实权重上，$q^*$ 处 $|H_{\text{res}}|/|U''|$ 仅 `1.03%`，而在初始 $q_0$ 处高达 `195.05%`（`0.78%` 样本处于负曲率区），完全印证上述边界。

---

## 二、Direction A：预测头瓶颈、尺度几何与路径无关等价定理

### 命题 2（预测头局部鼓包与尺度-运算相容性定理）
- **前提**：设冻结视觉编码器 $E_\theta: \mathcal{I} \to \mathbb{R}^D$ 在训练支撑 $\mathcal{R}_{\text{tr}} = [5, 12) \cup (18, 24]$ 上形成近似线性嵌入：$E_\theta(I_r) = u_0 + r \cdot v + \eta(r)$，其中 $\|\eta(r)\| \le \delta$ 为全区间 `[5, 24]`（含未见缺口 `[12, 18]`）上的小非线性残差。比较以下读出机制：
  - $H_0$：两层 `tanh` 非线性头 + `softplus`；
  - $H_1$：原始尺度单层仿射读出 $a_1(z) = w^\top z + b$；
  - $H_2$：对数尺度单层仿射读出 $a_2(z) = \exp(w^\top z + b)$；
  - $H_3$：最小正值读出 $a_3(z) = c \cdot \mathrm{softplus}(w^\top z + b) + \varepsilon$；
  - $H_4$：一维严格单调读出 $a_4(z) = \psi_{\text{mon}}(w^\top z + b)$（$\psi_{\text{mon}}' > 0$）；
  - $H_5$：无额外可训练预测头（直接输出编码器坐标 $z_0$ 或固定无标签投影）。
- **结论【数学证明】**：
  1. **原始尺度仿射读出 $H_1$ 的缺口无鼓包性质**：若 $w^\top v = 1$，则对任意 $r \in [12, 18]$，
     $$|a_1(E_\theta(I_r)) - (r + c_0)| = |w^\top \eta(r)| \le \|w\|_2 \delta,$$
     其对半径的二阶曲率 $|a_1''(r)| = |w^\top \eta''(r)|$ 仅受编码器自身几何残差控制，**读出头本身引入零额外局部曲率鼓包**。且在加法四端关系迁移 $T_+(a_a, a_b, a_c) = a_c + (a_b - a_a)$ 下，误差满足 $|T_+ - r_d| \le 3 \|w\|_2 \delta$（无指数放大）。
     *边界与代价*：$H_1$ 无全局正值硬约束；当外推至极小半径（如 $r \to 0$）且截距偏负时，可能出现非法预测 $a_1 \le 0$（必须显式记录非法率，禁止静默删除）。
  2. **对数尺度读出 $H_2$ 的指数放大与运算相容性**：$H_2$ 严格保证 $a_2 > 0$（非法率恒为 `0`），在**乘法比值关系迁移** $T_\times(a_a, a_b, a_c) = a_c \cdot a_b / a_a$（等价于对数空间加法 $q_c + q_b - q_a$）下天然精确相容。但若将 $H_2$ 的原始输出直接带入**加法关系迁移** $T_+$，一方面存在代数失配：
     $$\exp(q_c) + \exp(q_b) - \exp(q_a) \ne \exp(q_c + q_b - q_a),$$
     另一方面若线性层在缺口处存在对数偏差 $\Delta q$，指数映射将其放大为 $\Delta a \approx r(e^{\Delta q} - 1)$，在大半径端产生非对称偏差；此外，若编码器天然线性编码 $r$ 而非 $\log r$，用 $w^\top z + b$ 拟合 $\log r$ 在 `[5, 12)` 与 `(18, 24]` 间会产生系统性凹向弦差（在缺口中点 $r=15$ 处，$\log r$ 与两端割线的固有弯曲误差可达 $\approx 0.04$ 对数单位 $\approx 0.6\text{ px}$！）。
  3. **两层非线性头 $H_0$ 的过拟合鼓包机制**：$H_0$ 拥有 $16$ 个自由折点 `tanh(w_k^T z + b_k)`，在缺失区间 `[12, 18]` 无训练样本约束，极易在区间边缘拟合局部曲率后在空缺内部形成高阶振荡/饱和鼓包（$|H_0''(r)| \gg 0$），即使编码器 $E_\theta$ 高度线性也会大幅恶化纯前向迁移误差。
  4. **软正值 $H_3$ 与单调 $H_4$ 的折中边界**：$\mathrm{softplus}(u)$ 当 $u \gg 1$ 时趋近仿射线性（$\mathrm{softplus}''(u) = \sigma(u)(1-\sigma(u)) \to 0$），仅在小尺度低激活区引入非线性弯曲；$H_4$ 强制单调可杜绝非单调反转鼓包，但若参数化曲率在缺口外拟合，仍可能引入单调弯曲偏差。
- **适用边界**：若编码器表征本身存在严重非线性折叠（$\delta$ 很大），仅替换预测头无法突破编码器自身的信息瓶颈；反之，若独立线性探针误差远低于 $H_0$，则预测头因果替换实验可直接检验误差归因。

### 命题 3（路径无关性与等价数学坐标共轭定理 — Direction C1）
- **前提**：设 $\phi: \mathbb{R}_+ \to \Omega \subseteq \mathbb{R}$ 为严格单调光滑微分同胚（例如 $\phi(r)=r$、$\phi(r)=\log r$、$\phi(r)=r^2$、$\phi(r)=1/r$）。
- **结论【数学证明】**：若模型学得潜坐标 $u(I) \approx \phi(r_I)$ 及共享结构规律 $\tilde{F}_\phi(s, u) = F_{\text{disk}}(s / \phi^{-1}(u))$，并配合与 $\phi$ 共轭的群运算
  $$u_a \star_\phi u_b \star_\phi u_c := \phi\!\left(\phi^{-1}(u_c) \circ \phi^{-1}(u_b) \circ \phi^{-1}(u_a)^{-1}\right),$$
  则对任意合法物理关系迁移与反演，不同坐标表示实现**严格同构的观测预测与泛化行为**，具有相同的结构残差零点集与排序不变量（MRR / Spearman）。
- **科研推论**：不得因神经网络选择了 $r$、$\log r$、$r^2$ 或 $1/r$ 中的某一种而非人类预设的唯一公式而判定其失败；只要坐标非退化、运算相容、可逆且在独立验证中稳定泛化，均应视为合法数学表达。

---

## 三、Direction C & F：仿射商空间纠偏、可辨识边界与不可避免的离散化限制

### 命题 4（$\varepsilon > 0$ 近似不变性与非平移不变性定理）
- **前提**：设 $I' = \alpha S + b_0$（$\alpha > 0$），$\mathcal{N}_\varepsilon(I) = (I - \mu_I) / \sqrt{\sigma_I^2 + \varepsilon}$（$\varepsilon > 0$）。
- **结论【数学证明】**：
  1. **近似乘法不变性误差上界**：
     $$\left\|\mathcal{N}_\varepsilon(I') - \mathcal{N}_\varepsilon(S)\right\|_\infty = \left|\frac{\sqrt{\sigma_S^2 + \varepsilon}}{\sqrt{\sigma_S^2 + \varepsilon/\alpha^2}} - 1\right| \|\mathcal{N}_\varepsilon(S)\|_\infty \le \frac{\varepsilon |1 - \alpha^{-2}|}{2 \sigma_S^2} \|\mathcal{N}_\varepsilon(S)\|_\infty.$$
     仅当 $\varepsilon \ll (\alpha \sigma_S)^2$ 时近似精确不变；在极低对比度 $\alpha \to 0$ 时必然失效（B18 Audit 实测 $\varepsilon=10^{-4}, \alpha=0.01$ 时最大像素偏差达 `1.410`）。
  2. **平移等变性 $\ne$ 网络平移不变性**：全局均值-标准差标准化对不越界平移 $T_t$ 满足等变性 $\mathcal{N}_\varepsilon(T_t I) = T_t \mathcal{N}_\varepsilon(I)$；加入 2D 线性去趋势后因固定画布坐标与平移前景内积变化，连精确平移等变性亦被破坏（实测视图误差 `0.119`）。且后续非平移不变骨干（含 `Flatten` 的 CNN 与绝对位置编码 ViT）使完整网络不具空间平移不变性（B18 Audit 实测 4 px 平移导致 CNN 漂移 `9.36%` vs 乘法漂移 `0.08%`）。
  3. **有限分辨率、抗锯齿、量化与裁切限制**：在 $64 \times 64$ 8-bit 离散网格上，不同连续半径在量化步长 $\sim 0.01\text{–}0.03\text{ px}$ 内可生成完全相同图像（物理分辨极限）；抗锯齿盒核卷积在极小半径处引入 $O(1/r^2)$ 系统曲线偏移；物体触碰画布边界破坏边框背景估计；椭圆退化为正圆（$r_{\text{maj}} \to r_{\text{min}}$）时旋转角 Fisher 信息量归零；$\alpha = 0$ 时几何信息彻底不可辨识。

---

## 四、Direction B：最小真实监督的五类数学角色与错误规律排斥界

### 命题 5（尺度锚定样本复杂度与错误规律检验界）
- **前提**：设模型经无标签数学结构学习获得单调线性尺度表示 $a(I) = k^{-1} r_I + c + \xi_I$（其中随机误差 $\mathbb{E}[\xi_I] = 0, \mathrm{Var}(\xi_I) = \sigma_\xi^2$）。
- **结论【数学证明】**：
  1. **角色 B（仅作物理尺度锚点）**：利用训练支撑上独立抽取的 $N_{\text{cal}}$ 个真实标签仅拟合 1–2 参数仿射校准（不向编码器或规律反传梯度），其校准偏差方差为 $O(\sigma_\xi^2 / N_{\text{cal}})$；即使 $N_{\text{cal}} \in \{10, 50, 100\}$ 即可将物理单位误差压至 $\sim \sigma_\xi / \sqrt{N_{\text{cal}}}$，且零改变模型内部结构关系。
  2. **角色 C/E（独立验证与防错误规律污染）**：设候选规律 $F_{\text{wrong}}$ 在验证分布上经无标签反演得到的预测与真实半径之间存在不可约结构偏差 $\Delta_{\text{wrong}} = \mathrm{RMSE}(a_{\text{inv}}(F_{\text{wrong}}), r) > \Delta_{\text{valid}}$。则在独立监督验证集 $N_{\text{ver}}$ 上，基于 Hoeffding / Bernstein 不等式，仅需 $N_{\text{ver}} = O\!\left(\frac{\sigma^2}{(\Delta_{\text{wrong}}^2 - \Delta_{\text{valid}}^2)^2} \log \frac{1}{\delta}\right)$ 个真实标签即可以至少 $1 - \delta$ 概率准确淘汰错误规律；而在联合损失 $\mathcal{L} = \mathcal{L}_{\text{struct}}(F_{\text{wrong}}) + \lambda_{\text{sup}} \mathcal{L}_{\text{sup}}$ 中，真实监督作为刚性锚点直接将稳态偏置压缩为无监督错误漂移的 $\frac{1}{1 + \lambda_{\text{sup}} \kappa_{\text{sup}} / \kappa_{\text{wrong}}}$（且配以少量真实标签门控可在训练初期即截断错误规律反馈）。
- **科研纪律**：无论真实标签充当直接监督（A）、物理锚点（B）、规律验证（C）、结构选择（D）还是纠错门控（E），**全部计入总监督预算**并分开统计。

---

## 五、Direction D：渐进式双向协同演化的解耦条件与 A–E 判定公理

### 命题 6（冷启动死锁消除、全局×逐样本软门控与真实双向协同的必要条件）
- **前提**：初始规律 $F^{(0)}$ 的留出奇数位移残差为 $E_{\text{val}}^{(0)}$。
- **结论【数学证明】**：
  1. **双重死锁成因与渐进交接消除**：
     - (a) B1.7 硬门控死锁：若编码器更新门控与规律更新门控同时依赖硬阈值 $\mathbb{I}(E_{\text{val}} < \tau)$，则当 $E_{\text{val}}^{(0)} > \tau$ 时系统进入零梯度死锁（解释 B1.7 `VeryWeak35` `Alt-Gated-Anchored` `gate=0.000`）。
     - (b) 次级冻结死锁（Pilot C v1 发现）：若在 $\gamma \approx 0$ 阶段仅用截断梯度的 $a_{\text{safe}}.\text{detach}()$ 更新 $F_\phi$ 而跳过编码器更新，则编码器输出长期停留在噪声初态，$F_\phi$ 同样无法突破残差阈值。
     - **渐进残差交接解耦机制**：引入**全局规律可信度门控 × 逐样本反演有效门控**的乘积软权重
     $$\gamma_{\text{global}} = \sigma\!\left(\frac{\tau_{\text{val}} - \bar{E}_{\text{val}}}{T}\right), \quad \gamma_i = \gamma_{\text{global}} \cdot \sigma\!\left(\frac{\tau_{\text{val}} - E_{\text{val}}(I_i)}{T}\right) \cdot \mathbb{I}\!\left(\Delta_{\text{split}}(I_i) < \delta_{\max}\right) \cdot \mathbb{I}\!\left(h_{I_i} > h_{\min}\right),$$
     令 $\bar{\gamma} = \frac{1}{B}\sum_i \gamma_i \in [0, 1]$，采用凸交接目标
     $$\mathcal{L}_{\text{prog}} = (1 - \bar{\gamma}) \mathcal{L}_{\text{struct,base}}(E_\theta, F_\phi) + \bar{\gamma}\left(\mathcal{L}_{F,\text{SC}}^{(\gamma)} + \mathcal{L}_{E,\text{SC}}^{(\gamma)}\right).$$
     当 $\bar{\gamma} \approx 0$ 时，系统完全退化为仅在基础支撑实测结构观测上的联合直接结构训练（绝不向 OOD 池注入未验证伪目标），使正确规律族的 $(E_\theta, F_\phi)$ 自由演化至 $\bar{E}_{\text{val}} < \tau_{\text{val}}$；随后 $\bar{\gamma}$ 平滑开启，将自校正知识渐进传递至未见 OOD 池，并辅以独立验证集上的保守回滚。
  2. **全局门控区分“未成熟正确规律”与“局部拟合错误规律”**：仅用逐样本门控时，结构错误的规律（如 `Additive64`）仍可能在训练均值半径附近局部满足 $E_{\text{val}}(I_i) < \tau_{\text{val}}$ 从而放行约 50% 错误样本（Pilot C v2 实证：`g_late = 0.513`，`dev_gap = 4.38 px`）。引入分布级全局门控 $\gamma_{\text{global}}$ 后，因正确比值族满足 $\lim_t \bar{E}_{\text{val}} = \varepsilon_{\text{disc}} \approx 5\times 10^{-4} < \tau_{\text{val}}$（$\gamma_{\text{global}} \to 1$），而错误平移族受群不可约失配下界 $\inf_\phi \bar{E}_{\text{val}}(F_{\text{add},\phi}) \ge \Delta_{\text{group}} \approx 3.9 \times 10^{-3} \gg \tau_{\text{val}}$ 约束（$\gamma_{\text{global}} \approx 0$），在无任何真实标签条件下精准截断错误规律反馈。
  3. **双向协同（E 类）成立的严格必要条件**：若仅在 1D 洁净圆全支撑 `[5,12)∪(18,24]` 上训练，独立训练的 $F_\phi$ 已逼近离散量化下限 $\varepsilon_{\text{disc}} \approx 0.030\text{ px}$，几乎无进一步压降空间（导致 B1.7 B 类失败）。唯有当初始规律远离下限或新分布样本（如稀疏支持 `[5,7.5)∪(21.5,24]` + 未见缺口池）为 $F_\phi$ 提供独立训练未能充分利用的高精度坐标信息时，改善后的编码器才可能实质性推动 $F_\phi$ 超越计算匹配的独立训练。

---

## 六、Direction E & F：旋转矩形精确可分离定理与无偏结构选择准则

### 命题 7（旋转实心矩形的精确可分离自相关定理）
- **前提**：设任意中心平移 $c$、半边长 $(h_x, h_y)$、旋转角 $\theta \in [0, \pi)$ 的均匀实心矩形 $\mathcal{R} = \{x : |e_1^\top (x - c)| \le h_x, \; |e_2^\top (x - c)| \le h_y\}$，其中 $e_1 = (\cos\theta, \sin\theta)^\top, e_2 = (-\sin\theta, \cos\theta)^\top$。
- **结论【数学证明】**：对任意二维位移向量 $v \in \mathbb{R}^2$，令局部坐标投影 $v_1 = e_1^\top v, v_2 = e_2^\top v$。因矩形在局部正交基下是两一维区间的笛卡尔积 $[-h_x, h_x] \times [-h_y, h_y]$，其重叠面积精确分解为两方向重叠长度之积：
  $$C_{\mathcal{R}}(v) = \frac{\mathrm{Area}(\mathcal{R} \cap (\mathcal{R} + v))}{\mathrm{Area}(\mathcal{R})} = F_{\text{tri}}\!\left(\frac{|v_1|}{h_x}\right) \cdot F_{\text{tri}}\!\left(\frac{|v_2|}{h_y}\right), \qquad F_{\text{tri}}(u) = \max\!\left(0, 1 - \frac{u}{2}\right).$$
- **推论（Direction E 候选结构 `C6_2D_RectSeparable`）**：无需硬编码分段线性公式 $1 - u/2$，仅指定乘积可分离结构族 $C(v) = F_\phi(|e_1^\top v|/h_x) \cdot F_\phi(|e_2^\top v|/h_y)$（由单个 49 参数 1D 模板 $F_\phi$ 与 3 自由度 $(h_x, h_y, \theta)$ 构成），即可严格覆盖任意轴对齐与旋转矩形，从正面补全 B1.7 定理 6 仅给出矩形负边界的空白。

### 命题 8（纠正 B1.7 MDL 过惩罚的无量纲结构选择准则）
- **B1.7 缺陷剖析**：`B17/dir_f.py` 使用的 $N_{\text{val}} \log(\mathrm{MSE}_{\text{val}}) + (35 p_{\text{coord}} + 0.05 p_{\text{law}}) \log N_{\text{val}}$ 含人为构造的惩罚系数 `35`，每增加 1 维潜坐标强行施加 $\approx +208$ nats 惩罚，等价于要求高维结构把留出误差降低 $\exp(208/384) = 1.72\times$ 才被允许选中，导致轴对齐椭圆与旋转椭圆全部被错误压回 1D 尺度比。
- **纠正后的双机制无魔数准则【数学形式】**：
  严格区分共享规律参数 $p_{\text{law}}$、编码器参数 $p_{\text{enc}}$（全部候选共享同一骨干故抵消）、单样本潜坐标自由度 $p_{\text{coord}}$ 与独立留出预测误差 $\widehat{\mathrm{MSE}}_{\text{odd}}$：
  1. **原则性跨滞后/跨射线预测风险 + 1-SE 简约规则（`CV-1SE`）**：在独立无标签验证集上逐图计算留出奇数位移均方误差 $e_i(M)$，得均值 $\bar{e}(M)$ 与样本标准误 $\mathrm{SE}(M)$。在所有满足 $\bar{e}(M) \le \min_{M'} \bar{e}(M') + \mathrm{SE}(M^*)$ 的最优等价候选集合中，选择总结构自由度 $(p_{\text{coord}}, p_{\text{law}})$ 最小者！该准则**零人工魔数惩罚权重**，天然惩罚过拟合自由模型（如 `Free_MLP` 留出误差高出 50×）同时在椭圆域上忠实保留显著降误差的 2D/3D 几何结构。
  2. **维度归一化标准 BIC（`Norm-BIC`）**：以有效独立滞后自由度 $D_{\text{eff}} = 4$（4 条射线每条 1 个独立曲率主自由度）按标准信息论尺度评估：
     $$\mathrm{BIC}_{\text{norm}}(M) = N_{\text{val}} D_{\text{eff}} \log(\widehat{\mathrm{MSE}}_{\text{odd}}(M) + 10^{-8}) + (p_{\text{coord}} \cdot D_{\text{eff}} + p_{\text{law}} / N_{\text{val}}) \log(N_{\text{val}} D_{\text{eff}}),$$
     与 `CV-1SE` 同步报告，且禁止事后按目标公式反调任何权重。
