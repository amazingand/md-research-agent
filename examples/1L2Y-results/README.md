# 1L2Y · Trp-cage TC5b

原始研究来自 J. W. Neidigh、R. M. Fesinmeyer 与 N. H. Andersen 的 *Designing a 20-residue protein*。随附 [1L2Y 原始 NMR 构象集](../peptide_demo/input/1L2Y.original.pdb) 和[提取的模型 1](../peptide_demo/input/1L2Y.model1.pdb)。模型 1 的 A 链含 20 个残基、304 个原子，PDB 文件 SHA-256 为 `51820449bf7dfb103da9796c39db4910fa73ed5c276e6fb3cb4e6880cd5761bc`。[PDB 记录](https://doi.org/10.2210/pdb1l2y/pdb) · [实验论文](https://doi.org/10.1038/nsb798)

[PyMOL 结构图](structure.png)以蓝色标出模型 1 中 A 链 2–8 位的 141 个原子。[绘图脚本](render.pml)内嵌坐标。将脚本放入独立目录，用开源 PyMOL 3.1.0 运行 `pymol -kcq render.pml` 可得到 `structure.png`。这幅图表示实验模型的静态结构。

[分析观察](OBSERVATIONS.md)与[逐帧 CSV](frames.csv)来自 GROMACS 三个短轨迹重复。每个重复包含 201 个生产帧，间隔 1 ps。CSV 保留时间、选区 RMSD、选区 Rg 和肽链内部氢键计数。文件摘要见 [SHA256SUMS](SHA256SUMS)。

## 署名与再使用

- 1L2Y 原始坐标、提取的模型 1 和 PML 中内嵌的坐标按 **CC0 1.0** 提供。引用时可使用结构 DOI 和上述实验论文。[wwPDB 使用政策](https://www.wwpdb.org/about/usage-policies) · [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/)
- 本目录的原创图表、`frames.csv` 与 `OBSERVATIONS.md` 由 **MD Research Agent contributors** 以 **CC BY 4.0** 提供。建议署名为 “MD Research Agent contributors, *1L2Y Trp-cage structural observations*, CC BY 4.0”，并链接本仓库和许可证。再发布修改版时请注明所做修改。[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- `render.pml` 的原创绘图代码按 **Apache-2.0** 提供；其内嵌的 PDB 坐标沿用上列 CC0 声明。[代码许可证](../../LICENSE)
