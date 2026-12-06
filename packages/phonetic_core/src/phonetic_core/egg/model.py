"""M03 local migration of v2 EGG behavior. Source: PENDING-EGG; provenance unresolved.
See NOTICE.txt. Pure numerical compatibility layer, no file/device/GUI access.
"""
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import numpy as np
from .config import EGGConfig


@dataclass
class EGGAnalysisResult:
    """EGG 分析结果"""
    # Time vectors
    time_vector: np.ndarray  # Original time vector for signals

    # Signals
    egg_signal_raw: np.ndarray
    egg_signal_processed: np.ndarray  # Filtered/Denoised
    audio_signal: np.ndarray

    # Events (Global)
    gci_times: List[float] = field(default_factory=list)
    goi_times: List[float] = field(default_factory=list)
    peak_times: List[float] = field(default_factory=list)

    # Derived Parameters (Global/Segment)
    cq_times: Optional[np.ndarray] = None
    cq_values: Optional[np.ndarray] = None
    sq_values: Optional[np.ndarray] = None

    # F0 Data (GCI event F0 and filtered-EGG Praat F0 are strictly separated)
    gci_f0_times: Optional[np.ndarray] = None
    gci_f0_values: Optional[np.ndarray] = None
    egg_praat_f0_times: Optional[np.ndarray] = None
    egg_praat_f0_values: Optional[np.ndarray] = None
    audio_f0_times: Optional[np.ndarray] = None
    audio_f0_values: Optional[np.ndarray] = None
    reaper_f0_times: Optional[np.ndarray] = None
    reaper_f0_values: Optional[np.ndarray] = None
    swift_f0_times: Optional[np.ndarray] = None
    swift_f0_values: Optional[np.ndarray] = None
    swift_f0_confidence: Optional[np.ndarray] = None

    # Metadata
    fs: int = 44100
    file_duration: float = 0.0

    # Glottal Movement
    glottal_movement_events: List[Tuple[float, str]] = field(default_factory=list)  # List of (time, type)
    preprocessing_config: Optional[EGGConfig] = None
    analysis_config: Optional[EGGConfig] = None
    method_version: str = 'egg-legacy/1'
    source_ids: Tuple[str, ...] = ('PENDING-EGG', 'SRC-PRAAT')

    @property
    def sample_duration_s(self) -> float:
        """Actual sample extent N/fs, distinct from legacy file_duration."""
        return len(self.time_vector) / self.fs

    @property
    def last_sample_time_s(self) -> float:
        return float(self.time_vector[-1]) if len(self.time_vector) else 0.
