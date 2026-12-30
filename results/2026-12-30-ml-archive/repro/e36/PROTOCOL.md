# E36 — 多视图跨时滞的无标签信息筛选
预冻结 2026-12-30 11:12 MYT。延续 E35，不使用真实金融数据、人工目标标签或额外 Codex。
H1：在两独立观测视图只共享任务潜变量 U 的情况下，跨视图未来协方差可抑制每个视图内部的缓慢无关变量。
H2：当两视图也共享缓慢干扰 V 时，固定跨时滞差 C(1)-C(8) 的线性白化后奇异向量比 C(1) 更倾向于中期状态 U，但目标本身很慢时可能失败。差分的是统计协方差而非当前样本标签，两个时滞都是严格未来。
生成四场景：独立干扰（U=.6, Vx,Vy=.98, independent）；共享干扰（U=.6,V=.98）；反向共享（U=.98,V=.6）；空目标（U=0,V=.98 shared）。各 U/V 独立标准高斯 AR1，观测为独立正交旋转的三个潜成分加 .08 iid Gaussian噪声；第三维独立白噪声。6 seeds 36013,36029,36047,36061,36083,36107；每种场景 train 80×128 trajectories, test 40×128，随机独立。相同单维压缩和标准化，训练只用视图与时序。基线:self maximizing abs eig symmetric Cxx1, cross1 max svd, cross8 max svd, crossdiff max svd(Cxy1-Cxy8), all training covariance whitening, fixed horizon; supervised raw-input ridge 与 oracle U仅用于评分，未参与表征。
评估独立测试集 U(t+1) standardized MSE（用训练 oracle label fit linear probe for evaluation only）, V(t+1) and U(t+1) abs corr, test variance, latent MSE。每场景/方案/seed一条。基准 MSE 恒预测训练均值；六种子成对。
H1 gate: independent cross1 相对 self 中位 MSE改善≥20%, 5/6正。
H2 gate: shared crossdiff 相对 cross1 中位改善≥20%, 5/6正；反向/空目标不能达到相同门槛，必须显示失败边界，不允许调参/复跑。
可学习的仅线性投影，非完整JEPA，不是无条件地学会任务，跨视图假设和时标先验是强条件；不能从本实验推导经济学Alpha或真实神经网络提升。