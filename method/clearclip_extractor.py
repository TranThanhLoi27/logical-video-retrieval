"""Method 2 Vision Backbone: Frozen CLIP [CLS] + ClearCLIP ViT-B/16 (QQ^T, out_proj, ln_post)."""

from __future__ import annotations

import math
from typing import List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image


class ClearCLIPExtractor:
    """
    Wraps a frozen OpenAI CLIP ViT-B/16 model to extract:
      1. Standard [CLS] embeddings across tiles.
      2. Clean 1x1 ClearCLIP patch embeddings (no residual, no FFN, QQ^T attention,
         with out_proj W_O, ln_post, and visual proj W_vis).
      3. L2-normalized text embeddings.
    """

    def __init__(
        self,
        model_name: str = "ViT-B-16",
        pretrained: str = "openai",
        device: str = "cuda",
        use_fp16: bool = True,
    ) -> None:
        import open_clip

        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.dtype = torch.float16 if (use_fp16 and self.device.type == "cuda") else torch.float32

        model_kwargs = {"pretrained": pretrained, "device": self.device}
        if pretrained == "openai":
            try:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    f"{model_name}-quickgelu", **model_kwargs
                )
            except Exception:
                model, _, preprocess = open_clip.create_model_and_transforms(
                    model_name, **model_kwargs
                )
        else:
            model, _, preprocess = open_clip.create_model_and_transforms(
                model_name, **model_kwargs
            )
        model.eval()
        for p in model.parameters():
            p.requires_grad_(False)
        if self.dtype == torch.float16:
            model = model.half()

        self.model = model
        self.preprocess = preprocess
        self.tokenizer = open_clip.get_tokenizer(model_name)
        self.batch_first = bool(getattr(self.model.visual.transformer.resblocks[0].attn, "batch_first", False))
        proj = getattr(self.model.visual, "proj", None)
        if proj is not None and hasattr(proj, "shape") and len(proj.shape) == 2:
            self.embed_dim = int(proj.shape[1])
        else:
            self.embed_dim = int(getattr(self.model.visual, "output_dim", 512))

    @torch.inference_mode()
    def encode_text(self, texts: List[str]) -> torch.Tensor:
        """Encode a list of strings into L2-normalized CLIP text embeddings (M, D)."""
        if not texts:
            return torch.empty((0, self.embed_dim), device=self.device, dtype=self.dtype)
        tokens = self.tokenizer(texts).to(self.device)
        feats = self.model.encode_text(tokens)
        return F.normalize(feats.float(), dim=-1).to(self.dtype)

    @torch.inference_mode()
    def extract_tiles(
        self, tiles: List[Image.Image]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward N_tile images through frozen CLIP ViT-B/16, returning:
          - cls_feats: (N_tile, D) L2-normalized standard [CLS] embeddings
          - patch_feats: (N_tile, 14, 14, D) L2-normalized ClearCLIP 1x1 patches
        """
        batch = torch.stack([self.preprocess(t) for t in tiles]).to(self.device, dtype=self.dtype)
        b_size = batch.shape[0]
        visual = self.model.visual
        last_blk = visual.transformer.resblocks[-1]

        captured: List[torch.Tensor] = []

        def _pre_hook(_mod, args):
            captured.append(args[0].detach())

        handle = last_blk.register_forward_pre_hook(_pre_hook)
        try:
            cls_raw = self.model.encode_image(batch)
        finally:
            handle.remove()

        cls_feats = F.normalize(cls_raw.float(), dim=-1).to(self.dtype)

        x_in = captured[0]
        # Normalize to (B, N_tok, C) regardless of Transformer.batch_first (197 for ViT-B/16, 50 for ViT-B/32)
        if x_in.shape[0] != b_size:
            x_in = x_in.permute(1, 0, 2)
        n_tok = int(x_in.shape[1])
        c_dim = int(x_in.shape[-1])
        gh = gw = int(math.isqrt(n_tok - 1))

        # ClearCLIP patch stream: ln_1 -> QQ^T self-attention -> out_proj (W_O) -> ln_post -> W_vis
        # (Drops residual connection and FFN)
        x_norm = last_blk.ln_1(x_in)
        attn = last_blk.attn
        num_heads = attn.num_heads
        head_dim = c_dim // num_heads

        if attn.in_proj_weight is not None:
            qkv = F.linear(x_norm, attn.in_proj_weight, attn.in_proj_bias)
            q, _, v = qkv.chunk(3, dim=-1)
        else:
            q = F.linear(x_norm, attn.q_proj_weight, attn.in_proj_bias[:c_dim] if attn.in_proj_bias is not None else None)
            v = F.linear(x_norm, attn.v_proj_weight, attn.in_proj_bias[2 * c_dim :] if attn.in_proj_bias is not None else None)

        # Reshape (B, N_tok, C) -> (B, num_heads, N_tok, head_dim)
        q = q.reshape(b_size, n_tok, num_heads, head_dim).permute(0, 2, 1, 3)
        v = v.reshape(b_size, n_tok, num_heads, head_dim).permute(0, 2, 1, 3)

        # Symmetric QQ^T attention
        attn_weights = torch.matmul(q, q.transpose(-2, -1)) / math.sqrt(head_dim)
        attn_probs = F.softmax(attn_weights.float(), dim=-1).to(q.dtype)
        attn_out = torch.matmul(attn_probs, v)  # (B, num_heads, N_tok, head_dim)

        # Recombine heads and apply out_proj (W_O)
        attn_out = attn_out.permute(0, 2, 1, 3).reshape(b_size, n_tok, c_dim)
        attn_out = attn.out_proj(attn_out)

        # Drop [CLS], apply ln_post and visual.proj (W_vis)
        patch_tokens = visual.ln_post(attn_out[:, 1:, :])  # (B, gh*gw, C)
        if visual.proj is not None:
            patch_tokens = patch_tokens @ visual.proj

        patch_feats = F.normalize(patch_tokens.float(), dim=-1).to(self.dtype)
        patch_feats = patch_feats.reshape(b_size, gh, gw, -1)
        return cls_feats, patch_feats
