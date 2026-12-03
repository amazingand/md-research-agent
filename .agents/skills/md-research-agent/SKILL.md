---
name: md-research-agent
description: 用本地 MD Research Agent 检查 PDB、记录结构异常、按残基生成待审批的研究草案，并保留来源。
---

先读仓库 README 和用户指定研究目录的交接记录。使用已安装的 md-research-agent CLI。只读结构检查使用 `md-research-agent --workspace <目录> inspect <相对PDB路径>`。草案使用 `md-research-agent --workspace <目录> research "<问题>" --study-id <标识> --pdb <相对路径>`。

可将结构检查、待决项、工具版本和产物路径交还给上层工作台。保留源文件和残基地址。科学协议批准、作业执行、退出状态、分析结果和采样充分性分别记录。使用当前研究的协议和授权。MCP 为可选接口，使用同一 workspace。
