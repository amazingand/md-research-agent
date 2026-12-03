"""可解释的中英文局部稳定性请求解析，不伪装为通用自然语言推理。"""

import re
from typing import Literal

from md_agent.preparation import StructureInspection
from md_agent.schemas.core import ContractModel, Text
from md_agent.schemas.simulation import ResidueAddress, SimulationDraft


class ResidueRegion(ContractModel):
    chain_id: str | None
    start: int
    end: int
    model_id: int | None


class ResearchRequest(ContractModel):
    original_text: Text
    parser: Literal["local-stability-rules-v0.1"] = "local-stability-rules-v0.1"
    research_object: Literal["peptide", "protein", "unspecified"]
    goal: Literal["local_stability"] | None
    requested_region: ResidueRegion | None
    unresolved_choices: tuple[Text, ...]
    limitations: tuple[Text, ...]


class ResearchDraft(ContractModel):
    request: ResearchRequest
    draft: SimulationDraft
    method_candidate: Literal["classical_md"] | None
    method_rationale: Text
    analysis_objectives: tuple[Text, ...]
    target_residues: tuple[ResidueAddress, ...]
    structure_sha256: str | None
    evidence_kind: Literal["engineering_draft_not_approved_protocol"] = "engineering_draft_not_approved_protocol"


def _mentioned_chains(text: str) -> set[str]:
    matches = re.findall(r"\bchain\s+([A-Za-z0-9])\b|([A-Za-z0-9])\s*链|链\s*([A-Za-z0-9])\b|\b([A-Za-z0-9]):(?=-?\d)", text, re.I)
    return {next(value for value in match if value) for match in matches}


def parse_research_request(text: str) -> ResearchRequest:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("科研需求不能为空文本")
    goal = "local_stability" if re.search(r"稳定性|local\s+stability|structural\s+stability", text, re.I) else None
    obj = ("peptide" if re.search(r"肽|peptide", text, re.I) else
           "protein" if re.search(r"蛋白|protein", text, re.I) else "unspecified")
    chains = _mentioned_chains(text)
    ranges = re.findall(r"(?:residues?\s*|残基\s*|(?<=[A-Za-z0-9]:))(-?\d+)\s*[-–—~至到]\s*(-?\d+)(?![A-Za-z0-9])", text, re.I)
    if not ranges:
        ranges = re.findall(r"(-?\d+)\s*[-–—~至到]\s*(-?\d+)\s*(?:号)?残基", text)
    unique_ranges = {(int(start), int(end)) for start, end in ranges}
    # 后续并列范围可省略 residues/残基 前缀；不能静默只取第一个。
    # 若数字区间还涉及时间等其他含义，有限解析器同样保留歧义待审。
    all_ranges = {(int(start), int(end)) for start, end in
                  re.findall(r"(?<![\d.])(-?\d+)\s*[-–—~至到]\s*(-?\d+)(?![\d.])", text)}
    if len(all_ranges) > 1:
        unique_ranges.update(all_ranges)
    model_tokens = re.findall(r"(?:\bmodel\s*|模型\s*)([+-]?\d+(?:\.\d+)?)(?![\w.])", text, re.I)
    model_ids = {int(value) for value in model_tokens if re.fullmatch(r"[1-9]\d*", value)}
    invalid_model = (any(not re.fullmatch(r"[1-9]\d*", value) for value in model_tokens)
                     or bool(re.search(r"\bmodel\b|模型", text, re.I) and not model_tokens))
    unresolved = []
    if re.search(r"\b(?:not|don't|avoid)\b|不要|不做|不研究", text, re.I):
        goal = None
        unresolved.append("需求含否定表达，有限解析器不自动解释其作用域；需确认目标")
    if goal is None:
        unresolved.append("仅支持明确的局部/结构稳定性问题；请明确研究目标")
    if obj == "unspecified":
        unresolved.append("研究对象未明确为肽或蛋白")
    if len(chains) > 1:
        unresolved.append("出现多个链标识，需明确目标链")
    if len(model_ids) > 1 or invalid_model:
        unresolved.append("模型编号存在歧义或无效")
    region = None
    if len(unique_ranges) != 1:
        unresolved.append("请给出唯一明确的目标残基范围，例如 chain A residues 15-30 或 A链残基15至30")
    else:
        start, end = next(iter(unique_ranges))
        if start > end:
            unresolved.append("残基范围起点大于终点")
        else:
            region = ResidueRegion(chain_id=next(iter(chains)) if len(chains) == 1 else None,
                                   start=start, end=end,
                                   model_id=next(iter(model_ids)) if len(model_ids) == 1 and 0 not in model_ids else None)
    if re.search(r"\d+[A-Za-z]\s*[-–—~至到]\s*\d+|\d+\s*[-–—~至到]\s*\d+[A-Za-z]", text):
        unresolved.append("带插入码的自然语言范围暂不支持；需用完整 ResidueAddress 明确选择")
        region = None
    return ResearchRequest(
        original_text=text, research_object=obj, goal=goal, requested_region=region,
        unresolved_choices=tuple(unresolved),
        limitations=("有限模式解析器，只处理已列出的链/模型/编号范围和局部稳定性意图",
                     "不解析否定、复杂条件、多研究目标或科学因果；结果必须结合用户原文核对",
                     "本解析不选择力场、质子化、温压、时长、重复数或计算预算"))


def build_research_draft(text: str, study_id: str,
                         inspection: StructureInspection | None = None, *,
                         selected_targets: tuple[ResidueAddress, ...] | None = None) -> ResearchDraft:
    request = parse_research_request(text)
    if selected_targets is not None:
        if inspection is None or not selected_targets:
            raise ValueError("显式目标需要已检查的结构和非空残基选择")
        selected_targets = tuple(ResidueAddress.model_validate(item) for item in selected_targets)
        available = {residue.address for residue in inspection.residues}
        if len(set(selected_targets)) != len(selected_targets) or not set(selected_targets) <= available:
            raise ValueError("目标包含重复地址或不在导入结构中的残基")
        if len({(a.model_id, a.chain_id) for a in selected_targets}) != 1:
            raise ValueError("当前目标选择须位于同一模型和同一链")
        region = request.requested_region
        first = selected_targets[0]
        mentioned_models = {int(value) for value in re.findall(r"(?:\bmodel\s*|模型\s*)([1-9]\d*)(?![\w.])", text, re.I)}
        if (_mentioned_chains(text) - {first.chain_id} or mentioned_models - {first.model_id}
                or any("模型编号" in item for item in request.unresolved_choices)):
            raise ValueError("研究问题中的模型或链与显式残基选择冲突或无效")
        if region and (region.chain_id not in {None, first.chain_id}
                       or region.model_id not in {None, first.model_id}
                       or {a.residue_number for a in selected_targets} !=
                       {r.address.residue_number for r in inspection.residues
                        if r.address.model_id == first.model_id and r.address.chain_id == first.chain_id
                        and region.start <= r.address.residue_number <= region.end}
                       or min(a.residue_number for a in selected_targets) != region.start
                       or max(a.residue_number for a in selected_targets) != region.end):
            raise ValueError("研究问题中的范围与显式残基选择冲突，请统一后生成草案")
        # 显式完整地址只解决范围未提供；其它语义歧义继续保留。
        if region is None and not re.search(r"\d+\s*[-–—~至到]", text):
            request = request.model_copy(update={"unresolved_choices": tuple(
                item for item in request.unresolved_choices if not item.startswith("请给出唯一明确的目标残基范围"))})
    unresolved = list(request.unresolved_choices)
    targets = ()
    region = request.requested_region
    structure_sha256 = None
    if inspection is None:
        unresolved.append("需要输入 PDB 并完成结构检查和目标残基映射")
    else:
        inspection = StructureInspection.model_validate(inspection)
        structure_sha256 = inspection.source_sha256
        if inspection.has_errors:
            unresolved.append("结构检查存在 error，必须解决后准备模拟体系")
        if any(issue.code in {"ALTLOC_UNRESOLVED", "NONSTANDARD_RESIDUE", "DECLARED_MISSING_RESIDUE",
                              "DECLARED_MISSING_ATOMS", "SEQRES_COORDINATE_DISCREPANCY"}
               for issue in inspection.issues):
            unresolved.append("结构存在待审查的替代构象、化学或缺失信息；不得自动修补")
        if selected_targets is not None:
            targets = selected_targets
        elif region is not None and not any("多个链" in item or "模型编号" in item for item in unresolved):
            model = region.model_id
            if model is None and len(inspection.models) == 1:
                model = inspection.models[0]
            chains = {residue.address.chain_id for residue in inspection.residues
                      if residue.standard_amino_acid and residue.address.model_id == model}
            chain = region.chain_id
            if chain is None and len(chains) == 1:
                chain = next(iter(chains))
            if model is None:
                unresolved.append("多模型结构需要指定起始 model")
            elif model not in inspection.models:
                unresolved.append("请求 model 不存在于 PDB")
            elif chain is None:
                unresolved.append("需要指定目标 chain")
            elif chain not in chains:
                unresolved.append("请求 chain 不存在于该模型的标准氨基酸中")
            else:
                targets = tuple(residue.address for residue in inspection.residues
                                if residue.address.model_id == model and residue.address.chain_id == chain
                                and region.start <= residue.address.residue_number <= region.end)
                observed_numbers = {address.residue_number for address in targets}
                # 只检查端点与映射，不把中间编号空隙直接解释为物理缺失。
                if region.start not in observed_numbers or region.end not in observed_numbers:
                    unresolved.append("目标范围端点未映射到坐标残基；需核对编号与结构")
                if any(address.insertion_code for address in targets):
                    unresolved.append("目标范围包含插入码；已保留完整地址，需确认范围选择含义")
    unresolved.extend(("确认完整体系上下文，不能仅裁剪目标片段并假定其行为不变",
                       "选择并溯源力场、水/离子模型、质子化、末端及任何非标准参数",
                       "明确温压耦合、约束、时间步、预处理/平衡/生产时长和独立重复",
                       "明确分析对齐/PBC/参考结构、抽样间隔、不确定性与判定标准",
                       "明确引擎、环境、预算并完成正式协议审查批准"))
    method = "classical_md" if request.goal == "local_stability" and request.research_object != "unspecified" else None
    return ResearchDraft(
        request=request,
        draft=SimulationDraft(study_id=study_id, objective=text, unresolved_choices=tuple(dict.fromkeys(unresolved))),
        method_candidate=method,
        method_rationale=("将经典 MD 作为局部构象波动研究的候选；同时分析完整体系与目标区域。"
                          "该候选不自动适用于反应、显著质子转移或已知稀有事件，也不指定采样充分性。"
                          if method else "需求尚不满足有限解析器的范围，不能确定方法候选。"),
        analysis_objectives=("对齐后全体系与局部 RMSD/RMSF", "整体与目标区域 Rg",
                             "DSSP 二级结构随时间变化", "氢键和接触图的时序与占有率",
                             "独立重复的分布比较、统计不确定性和采样诊断；不以单曲线平台宣称收敛"),
        target_residues=targets, structure_sha256=structure_sha256)
