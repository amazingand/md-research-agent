# Trp-cage 局部结构的短轨迹示例协议

本模板供研究者审阅。研究对象为 1L2Y 的 NMR 模型 1，全链 A 的残基 1–20 均参与体系准备，观察区域为 A:2–8。可研究给定观察窗口内区域的结构偏离及重复间差异。数据来源与实验结构的使用条件见[结构与结果说明](../examples/1L2Y-results/README.md)。

## 体系与原生输入

示例选用 ff14SB、TIP3P、自由带电端基和 282 K。按标准氨基酸质子化候选处理，先确认末端、逐残基电荷与总电荷；正交水盒留 12 Å 边界，用 Cl⁻ 中和。体系准备后检查原子映射、键连、质量、净电荷、周期盒与参数来源。输入设置和随机种子列于[参数清单](../examples/peptide_demo/protocol/candidate_parameters.json)。ff14SB 的适用性与局限参见[原始力场论文](https://doi.org/10.1021/acs.jctc.5b00255)。

| 阶段 | 参数 |
|---|---|
| 最小化 | 最多 5,000 步。GROMACS 使用最陡下降法，最大力目标 1,000 kJ·mol⁻¹·nm⁻¹；AMBER 使用最陡下降法，RMS 梯度目标 0.1 kcal·mol⁻¹·Å⁻¹。 |
| 温度适应 | 每个重复 100 ps NVT。GROMACS 使用 SD、无输入速度，AMBER 使用 Langevin 温控并生成初速度。 |
| 密度适应 | 每个重复 200 ps NPT，282 K、1 bar。从前一阶段的重启文件续接。GROMACS 使用各向同性 C-rescale，AMBER 使用各向同性 MC 压强调节。 |
| 生产与输出 | 三个重复，各 200 ps NVT，使用各自适应后的盒。步长 1 fs，坐标每 1 ps 保存。 |

长程静电采用 PME，短程截止 0.8 nm。GROMACS 输入明确给出邻居表半径、更新间隔和 LINCS 约束。AMBER 输入保留原生 Ewald、SHAKE 与重启选项。使用者在自己的体系和引擎上核对预处理输出、约束、实际步数、温压及最终状态。[GROMACS 参数手册](https://manual.gromacs.org/documentation/current/user-guide/mdp-options.html)

## 分析与解释

[已公开的分析示例](../examples/1L2Y-results/OBSERVATIONS.md)使用 A:2–8 骨架原子作拟合和测量。构象参考、原子映射、选择及统计单位影响 RMSD 的解释；应分别报告各重复的均值和曲线。三条短轨迹从共同结构出发，无法据此确定折叠平衡、慢过程速率或采样收敛。

实际执行前，研究者需确定适用的方法、引擎、预测误差来源和资源限额，独立记录审批、程序版本、输入摘要与检查结果。安装工作台或生成该模板不会提交模拟作业。
