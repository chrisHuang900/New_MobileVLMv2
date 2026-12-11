"""Builds a tiny random PaliGemma2 (real tokenizer, 56px / 112px images) for laptop tests.

Usage: python tests/make_tiny.py OUT_DIR
Writes OUT_DIR/tiny-56 (16 visual tokens, plays the "224" model) and
OUT_DIR/tiny-112 (64 visual tokens, plays the "448" model).
"""
import os
import sys

import torch
from transformers import PaliGemmaConfig, PaliGemmaForConditionalGeneration, PaliGemmaProcessor

REAL = "google/paligemma2-3b-pt-224"


def make(out_dir, image_size):
    real = PaliGemmaConfig.from_pretrained(REAL)
    n_tokens = (image_size // 14) ** 2
    cfg = PaliGemmaConfig(
        vision_config=dict(
            model_type="siglip_vision_model", hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=2, patch_size=14, image_size=image_size, projection_dim=64,
            num_image_tokens=n_tokens, vision_use_head=False,
        ),
        text_config=dict(
            model_type="gemma2", hidden_size=64, intermediate_size=128, num_hidden_layers=4,
            num_attention_heads=2, num_key_value_heads=1, head_dim=32, vocab_size=real.text_config.vocab_size,
            attn_logit_softcapping=50.0, final_logit_softcapping=30.0, query_pre_attn_scalar=32,
            num_image_tokens=n_tokens, sliding_window=4096,
        ),
        image_token_index=real.image_token_index, projection_dim=64, hidden_size=64,
        bos_token_id=2, eos_token_id=1, pad_token_id=0,
    )
    torch.manual_seed(0)
    model = PaliGemmaForConditionalGeneration(cfg)
    processor = PaliGemmaProcessor.from_pretrained(REAL)
    processor.image_processor.size = {"height": image_size, "width": image_size}
    processor.image_processor.image_seq_length = n_tokens
    processor.image_seq_length = n_tokens
    path = os.path.join(out_dir, f"tiny-{image_size}")
    model.save_pretrained(path)
    processor.save_pretrained(path)
    return path


if __name__ == "__main__":
    for s in (56, 112):
        print(make(sys.argv[1], s))
