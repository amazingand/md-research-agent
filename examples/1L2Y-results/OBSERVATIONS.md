# Trp-cage A:2–8 的短时结构观察

三个 GROMACS 生产重复各有 201 帧，覆盖 0–200 ps。使用共同的准备坐标作参考，在完整分子的坐标中用 A:2–8 的 28 个骨架原子作 Kabsch 拟合，随后计算同一选区的等权 RMSD。Rg 对所选原子按质量加权。[协议模板](../../docs/DEMO_PROTOCOL_DRAFT.md) · [逐帧数据](frames.csv)

| 重复 | 帧数 | 平均 RMSD（nm） | 平均 Rg（nm） |
|---|---:|---:|---:|
| 1 | 201 | 0.0381455 | 0.380278 |
| 2 | 201 | 0.0389553 | 0.377603 |
| 3 | 201 | 0.0278387 | 0.381921 |

每个均值都可按 CSV 的 replica 字段分组复算。三组从同一实验构象出发，短窗口内的帧间存在相关性。这些观察尚不足以确定肽的平衡稳定性、折叠速率或采样充分性。

[RMSD](rmsd_nm.png)、[Rg](rg_nm.png) 和[逐原子 RMSF](rmsf_nm.png) 使用相同的骨架选区。接触图显示选区原子间距离小于 0.8 nm 的帧占比。简化 DSSP 和 Baker–Hubbard 氢键统计使用整条肽链，氢键定义为 H–A 距离小于 0.25 nm 且 D–H–A 角大于 120°。DSSP 图使用拓扑中的零起始残基标签。

| 重复 | 接触图 | 简化 DSSP | 肽内氢键 |
|---|---|---|---|
| 1 | [接触](contacts-gromacs_production_1.png) | [DSSP](dssp-gromacs_production_1.png) | [氢键](hydrogen-bonds-gromacs_production_1.png) |
| 2 | [接触](contacts-gromacs_production_2.png) | [DSSP](dssp-gromacs_production_2.png) | [氢键](hydrogen-bonds-gromacs_production_2.png) |
| 3 | [接触](contacts-gromacs_production_3.png) | [DSSP](dssp-gromacs_production_3.png) | [氢键](hydrogen-bonds-gromacs_production_3.png) |

分析结果署名及再使用条件见[案例说明](README.md#署名与再使用)。
