# MD Research Agent

面向分子动力学研究的本地工作台。可导入自己的 PDB，检查结构，选择目标残基，生成待审批协议，并用可选的开源 PyMOL 导出结构图。项目提供 GROMACS 工作流、AMBER 原生输入、执行状态和轨迹分析的 Python 源码。你可以独立使用网页或命令行，也可以让科研助手调用同一入口。

![Trp-cage model 1, chain A residues 2–8](examples/1L2Y-results/structure.png)

## 安装和第一次打开

从 Ubuntu 24.04 x86-64 或 Windows 的 WSL 2 Ubuntu 24.04 开始，使用带 venv 的 Python 3.12、Git 和 Bash。在自己的可写目录执行以下命令。首次安装需要访问 GitHub 和 Python 包索引。

```bash
git clone https://github.com/amazingand/md-research-agent.git
cd md-research-agent
git checkout v0.3.1
python3.12 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/python -m pip check
.venv/bin/md-research-agent --workspace . inspect examples/peptide_demo/input/1L2Y.model1.pdb
bash start.sh open --port 8765
```

打开终端显示的本机网址，在“我的 PDB”导入 `examples/peptide_demo/input/1L2Y.model1.pdb`。选模型 1、链 A、残基 2 至 8，输入“研究肽链 A:2–8 的局部稳定性”，生成待审批协议。个人输入、交接记录与新结果保存在忽略跟踪的 `local-project/`。关闭后可用同一命令重新打开。已有服务占用端口时可改用 8766。

生成新的结构图需要 Conda。执行 `bash start.sh restore-pymol` 把 conda-forge 开源 PyMOL 3.1.0 安装到个人项目，再点击“生成 PyMOL 图解”。已生成的 PNG、PML 和真实轨迹分析图可直接从 [1L2Y 结果目录](examples/1L2Y-results/README.md) 查看。

- [给 Codex 或其他编程助手的安装提示词](INSTALL_PROMPT.md)
- [1L2Y 数据出处和验证范围](examples/1L2Y-results/README.md)
- [助手调用说明](.agents/skills/md-research-agent/SKILL.md)

创建虚拟环境需要带 ensurepip 的 Python 3.12。在 Ubuntu 上遇到 `ensurepip is not available` 时，可选择已有的完整 Python 3.12（包括 Conda 环境中的解释器）创建 .venv，或请系统管理员提供 python3.12-venv。

## 与科研助手配合

以 1L2Y 为例，Rosalind 可以帮助澄清“局部稳定性”对应的可观测量，科研工作台可以保存分析问题、来源和独立复核意见。调用 MD Research Agent 时传入研究目录、PDB 和目标残基，并把工具版本、输入摘要、实际结果文件和待决设置交回同一目录。以上两种助手均为可选。其他软件可直接复用 CLI 或 MCP。

## 源码与执行条件

`src/md_agent/` 包含引擎适配、预算与任务记录、本地和 SSH 执行、分析、报告、CLI 和可选 stdio MCP 接口。使用 MCP 时安装 `.[mcp]`，以 `md-research-agent --workspace <研究目录> serve` 启动。分析依赖可用 `pip install '.[science]'` 安装。新模拟需要可用的外部引擎、本次研究的协议和计算授权。历史三重复案例使用 GROMACS。库中同时保留 AMBER 的输入语义。

公开的 1L2Y 结果是既有计算的选定输出，初次安装只做结构检查。用 `python -m unittest discover -s tests` 运行回归测试；科学扩展和 PyMOL 的测试条件见[发布验证](VERIFICATION.md)。

## 许可与再分发

原创软件采用 Apache 2.0。1L2Y 存档坐标沿用 CC0，自制图表、分析数据与结果文字采用 CC BY 4.0。[范围、署名与第三方依赖](LICENSING.md)
