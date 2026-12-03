"""持久本地计算；真实 SLURM 集群支持须另行集成验证。"""

from .local import BackendError, LocalBackend, TrustedProgram
from .slurm import SlurmInterface, SlurmObservation, SlurmTransport

__all__ = ["BackendError", "LocalBackend", "TrustedProgram", "SlurmInterface", "SlurmObservation", "SlurmTransport"]
