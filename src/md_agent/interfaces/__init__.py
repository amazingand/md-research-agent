"""只读研究入口；不提供命令、授权或任务提交工具。"""

from .service import InterfaceResponse, InterfaceService, InspectionRequest, ResearchDraftRequest, StoredJobRequest

__all__ = ["InterfaceResponse", "InterfaceService", "InspectionRequest", "ResearchDraftRequest", "StoredJobRequest"]
