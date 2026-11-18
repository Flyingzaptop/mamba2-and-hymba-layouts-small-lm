"""Small language-model layouts with attention, Mamba-2 (SSD) or Hymba-style parallel mixers.

Parameter counting and size matching live in ``ssm_layouts.params``.
"""

from ssm_layouts.mamba2 import Mamba2
from ssm_layouts.model import MIXERS, LMConfig, SmallLM
from ssm_layouts.ssd import segsum, ssd_chunked, ssd_recurrent

__all__ = ["MIXERS", "LMConfig", "Mamba2", "SmallLM", "segsum", "ssd_chunked", "ssd_recurrent"]
