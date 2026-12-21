"""Model construction, LoRA, checkpoint loading and the shared forward used by train / extract.

No custom PaliGemma forward: we only swap `multi_modal_projector` and change the number of
image placeholder tokens the processor inserts. HF's native forward then does masked_scatter,
the prefix-LM mask (from token_type_ids), KV cache and generate() correctly.
"""
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import PaliGemmaForConditionalGeneration, PaliGemmaProcessor

from .data import answer_positions, text_positions
from .losses import hidden_cosine_loss, topk_kl_loss
from .projector import LDPv2Projector

# Gemma2 linear layers only; SigLIP has q/k/v_proj too, so anchor on language_model.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
# Optional (lora.vision: true): also adapt SigLIP, so it can learn features that survive the projector's pooling.
VISION_LORA_TARGETS = r".*vision_tower.*\.(q_proj|k_proj|v_proj|out_proj|fc1|fc2)"

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def set_visual_tokens(model, processor, n):
    processor.image_seq_length = n
    processor.image_processor.image_seq_length = n
    model.config.text_config.num_image_tokens = n
    model.config.vision_config.num_image_tokens = n


def build_model(cfg, dtype=None):
    """Base PaliGemma2 with the projector the config asks for (no LoRA yet).

    cfg keys: base_model, projector ('original' | 'ldpv2'), visual_tokens, downsample ('avgpool' | 'unshuffle'),
    projector_mlp (LDP-v2's Linear-GELU-Linear as a residual branch), warm_start, attn_implementation.
    """
    dtype = dtype or DTYPES[cfg.get("base_dtype", "float32")]
    model = PaliGemmaForConditionalGeneration.from_pretrained(
        cfg["base_model"], dtype=dtype, attn_implementation=cfg.get("attn_implementation", "eager"),
        # Hub kernels are downloaded at runtime and mostly target Ampere+; keep plain PyTorch ops on Turing.
        use_kernels=False,
    )
    processor = PaliGemmaProcessor.from_pretrained(cfg["base_model"])

    if cfg.get("projector", "original") == "ldpv2":
        old = model.model.multi_modal_projector
        vc = model.config.vision_config
        new = LDPv2Projector(old.linear.in_features, old.linear.out_features, cfg["visual_tokens"],
                             downsample=cfg.get("downsample", "avgpool"),
                             in_tokens=(vc.image_size // vc.patch_size) ** 2, mlp=cfg.get("projector_mlp", False))
        if cfg.get("warm_start", True):
            new.warm_start(old)
        model.model.multi_modal_projector = new.to(dtype)
        set_visual_tokens(model, processor, cfg["visual_tokens"])
    return model, processor


def add_lora(model, cfg):
    if cfg.get("init_from"):
        # Two-stage runs: continue from a trained adapter + projector; optimizer and schedule start fresh.
        model.model.multi_modal_projector.float()
        return PeftModel.from_pretrained(model, cfg["init_from"], is_trainable=True)
    lora = cfg.get("lora", {})
    peft_cfg = LoraConfig(
        r=lora.get("r", 16), lora_alpha=lora.get("alpha", 32), lora_dropout=lora.get("dropout", 0.05),
        target_modules=f"(?:{LORA_TARGETS})|(?:{VISION_LORA_TARGETS})" if lora.get("vision") else LORA_TARGETS,
        modules_to_save=["multi_modal_projector"],
    )
    # Trainable weights must be fp32 for GradScaler; the projector copy made by peft inherits this.
    model.model.multi_modal_projector.float()
    model = get_peft_model(model, peft_cfg)
    return model


def load_trained(cfg, ckpt_dir, merge=True, dtype=None):
    """Rebuild the base model from the training config and apply the saved adapter + projector."""
    model, processor = build_model(cfg, dtype=dtype)
    model = PeftModel.from_pretrained(model, ckpt_dir)
    if merge:
        model = model.merge_and_unload()
    return model, processor


def _unwrap(model):
    return model.get_base_model() if isinstance(model, PeftModel) else model


def softcapped_logits(pg, hidden):
    logits = pg.lm_head(hidden)
    cap = pg.config.get_text_config().final_logit_softcapping
    if cap is not None:
        logits = torch.tanh(logits / cap) * cap
    return logits


class VLMWithLoss(nn.Module):
    """Wraps PaliGemma so DDP sees a single forward that returns the losses.

    Logits are computed only at answer positions (the full [B, T, 257k] tensor would be ~GBs).
    """

    def __init__(self, model, image_token_id, kd_cfg=None):
        super().__init__()
        self.model = model
        self.image_token_id = image_token_id
        self.kd = kd_cfg or {}

    def run(self, batch, hidden_layers=None):
        pg = _unwrap(self.model)
        out = pg.model(
            input_ids=batch["input_ids"], pixel_values=batch["pixel_values"],
            attention_mask=batch["attention_mask"], token_type_ids=batch["token_type_ids"],
            output_hidden_states=list(hidden_layers) if hidden_layers else None, use_cache=False,
        )
        ans_pos = answer_positions(batch["labels"])
        logits = softcapped_logits(pg, out.last_hidden_state[ans_pos])
        targets = batch["labels"].roll(-1, dims=1)[ans_pos]
        hidden = None
        if hidden_layers:
            txt_pos = text_positions(batch["input_ids"], batch["attention_mask"], self.image_token_id)
            hidden = torch.stack([out.hidden_states[i][txt_pos] for i in hidden_layers])  # [L, N_txt, H]
        return logits, targets, hidden

    def forward(self, **batch):
        hidden_layers = self.kd.get("hidden_layers") if self.kd.get("hidden_weight", 0) > 0 else None
        logits, targets, hidden = self.run(batch, hidden_layers)
        ce = F.cross_entropy(logits.float(), targets)
        losses = {"ce": ce}
        total = self.kd.get("ce_weight", 1.0) * ce
        if self.kd.get("logit_weight", 0) > 0:
            assert batch["t_topk_val"].shape[0] == logits.shape[0], "teacher/student answer tokens misaligned"
            kl = topk_kl_loss(logits, batch["t_topk_val"], batch["t_topk_idx"], self.kd.get("temperature", 2.0))
            losses["kd_logit"] = kl
            total = total + self.kd["logit_weight"] * kl
        if hidden is not None:
            assert batch["t_hidden"].shape[:2] == hidden.shape[:2], "teacher/student text tokens misaligned"
            hl = hidden_cosine_loss(hidden, batch["t_hidden"])
            losses["kd_hidden"] = hl
            total = total + self.kd["hidden_weight"] * hl
        losses["loss"] = total
        return losses


def save_checkpoint(model, ckpt_dir):
    """Saves the LoRA adapter and the trainable projector (peft modules_to_save)."""
    os.makedirs(ckpt_dir, exist_ok=True)
    model.save_pretrained(ckpt_dir)
