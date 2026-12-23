"""Configuration and data structures for MACE-VR 2.0-Frame (v21+)."""

from dataclasses import dataclass, field
from typing import List, Literal, Optional


ScopeType = Literal["static_frame", "micro_temporal", "hybrid_AND", "hybrid_OR"]
RelationType = Literal["intrinsic_attr", "co_object", "garment_attr", "global"]


@dataclass
class NegationConstraint:
    """Single atomic negation constraint extracted by Method 1."""

    B_k: str
    H_k: List[str] = field(default_factory=list)
    C_keep: List[str] = field(default_factory=list)
    E_lex: List[str] = field(default_factory=list)
    rel_k: RelationType = "global"
    scope_k: ScopeType = "static_frame"

    def __post_init__(self) -> None:
        if not self.E_lex:
            self.E_lex = [self.B_k]
        # Enforce L_k <= 4 for p-value resolution
        self.E_lex = self.E_lex[:4]


@dataclass
class ParsedQuery:
    """Structured query output from Method 1."""

    raw_query: str
    A: str  # Empty string "" denotes pure negation (A = empty)
    constraints: List[NegationConstraint] = field(default_factory=list)
    is_taxonomic_conflict: bool = False
    conflict_reason: Optional[str] = None

    def __post_init__(self) -> None:
        # Enforce K <= 8
        self.constraints = self.constraints[:8]


@dataclass
class MACEConfig:
    """Hyperparameters and resource settings for MACE-VR 2.0-Frame (8GB GPU)."""

    # Model settings
    clip_model_name: str = "ViT-B-16"
    clip_pretrained: str = "openai"
    qwen_gguf_path: Optional[str] = None
    device: str = "cuda"
    use_fp16: bool = True

    # Tiling & Voronoi
    aspect_single_threshold: float = 1.15
    tile_overlap_min: float = 0.220
    patch_grid_size: int = 14
    tile_input_size: int = 224

    # Stage 1 retrieval
    alpha_steer: float = 0.008
    stage1_z_threshold: float = 1.0
    residual_norm_min: float = 0.15
    top_m_frames: int = 200
    top_m_videos: int = 200
    v_eval_per_video: int = 12
    stage1_lb_static_fallback: bool = False  # v16: True fixes silent -1e4 bug when LB is absent
    stage1_prompt_fusion: bool = False       # v16: True enables 2-view affirmative prompt ensemble

    # Spatial grounding
    mad_eps: float = 1e-4
    mask_sigmoid_temp: float = 2.0
    mask_z_shift: float = 1.5
    mask_threshold: float = 0.5
    dilation_weight: float = 0.75
    dilation_steps: int = 2
    fallback_cls_p_thresh: float = 0.10

    # Calibration & Scoring
    ref_bank_size: int = 2000
    ref_chunk_size: int = 500
    min_neg_samples: int = 100
    top_cls_trim_frac: float = 0.05
    tau_p: float = 0.030
    lambda_penalty: float = 0.40
    dual_scale_global_cls: bool = True
    dual_scale_mode: Literal["geom_mean", "fisher", "patch_only"] = "geom_mean"  # v16b: "fisher"
    single_mad_eps: bool = False             # v16: True avoids applying mad_eps twice
    forall_v_max_weight: float = 0.20        # v16: 0.50 (replaces hardcoded 0.2*v1 + 0.8*v2)
    neg_only_mode: Literal["v15_min_p", "probit_reflect"] = "v15_min_p"  # v16: "probit_reflect"
    neg_only_z0: float = 2.0                 # Open-vocab presence boundary on probit Z-scale
    hybrid_absence_bonus: float = 0.0        # v16: 0.08 sigmoid-gated absence bonus for hybrid queries
    hybrid_gate_center: float = 1.0          # Sigmoid gate center on z_A_vid
    hybrid_gate_scale: float = 1.0           # Sigmoid gate scale on z_A_vid
    naclip_spatial_smooth: bool = True
    auto_context_orthogonal: bool = True
    strict_primary_concept: bool = True
    temporal_motion_guard: bool = True
    temporal_static_delta_thresh: float = 0.03

    # UNSATISFIABLE & NMS
    unsat_v_thresh: float = 0.15
    unsat_p_a_thresh: float = 0.05
    unsat_z_a_thresh: float = 1.5
    temporal_nms_sec: float = 1.5
