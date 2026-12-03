"""受控Demo编排；正式协议批准不能由MCP调用者自行生成。"""

from .contracts import DemoAuthorization, preflight
from .execution import BudgetedExecutor

__all__ = ["DemoAuthorization", "preflight", "BudgetedExecutor"]
