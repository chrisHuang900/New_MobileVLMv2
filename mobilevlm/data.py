"""Datasets, prompts and collate functions shared by training, teacher extraction and evaluation.

Every sample gets a stable `uid` ("<task>:<id>") so the teacher targets extracted
by extract_teacher.py can be matched to the exact same text the student sees.
Sample selection is deterministic given the config seed.
"""
import collections
import os
import random

import torch
from datasets import load_dataset
from PIL import Image
from torch.utils.data import Dataset

TEXTVQA = "lmms-lab-encoder/textvqa"
DOCVQA = "pixparse/docvqa-single-page-questions"
COCO_KARPATHY = "yerevann/coco-karpathy"
POPE = "lmms-lab-encoder/POPE"  # 9,000 yes/no object-existence questions on COCO val2014 (adversarial/popular/random)
# Held-out benchmarks (no training data from them): charts need fine detail, GQA scene reasoning mostly does not.
CHARTQA = "lmms-lab-encoder/ChartQA"  # test: 2,500 (human + augmented)
GQA = "lmms-lab-encoder/GQA"          # testdev balanced: 12,578 questions on 398 images
GQA_QUESTIONS = 2500
OKVQA = "lmms-lab-encoder/OK-VQA"     # val2014: 5,046 questions needing outside knowledge, 10 answers each

# PaliGemma pt checkpoints were pretrained with these task prefixes.
VQA_PROMPT = "answer en {question}"
CAPTION_PROMPT = "caption en"
OCR_PROMPT = "ocr"
# Full-page OCR targets are cut to whole words within this many characters (~60 tokens): dense reading
# supervision without letting these samples dominate the token-averaged loss (QA answers are 1-6 tokens).
OCR_CHARS = 200
DOCOCR_PAGES = 500


def _mode(answers):
    return collections.Counter(a.strip() for a in answers).most_common(1)[0][0]


class _HFImages:
    """Lazily opened HF split; images are decoded only when indexed."""

    def __init__(self, name, split, config=None):
        self.name, self.split, self.config, self._ds = name, split, config, None

    def __getitem__(self, i):
        if self._ds is None:
            self._ds = load_dataset(self.name, self.config, split=self.split)
        return self._ds[i]["image"]


def _textvqa(split, mode):
    ds = load_dataset(TEXTVQA, split=split).remove_columns("image")
    images = _HFImages(TEXTVQA, split)
    items = []
    for i, row in enumerate(ds):
        items.append(dict(
            uid=f"textvqa:{row['question_id']}", task="textvqa", image_ref=(images, i),
            prompt=VQA_PROMPT.format(question=row["question"].strip()),
            answer=_mode(row["answers"]) if mode == "train" else None,
            refs=row["answers"],
        ))
    return items


def _docvqa(split, mode):
    ds = load_dataset(DOCVQA, split=split).select_columns(["question_id", "question", "answers"])
    images = _HFImages(DOCVQA, split)
    items = []
    for i, row in enumerate(ds):
        items.append(dict(
            uid=f"docvqa:{row['question_id']}", task="docvqa", image_ref=(images, i),
            prompt=VQA_PROMPT.format(question=row["question"].strip()),
            answer=row["answers"][0].strip() if mode == "train" else None,
            refs=row["answers"],
        ))
    return items


def _ocr_text(ocr_results, max_chars=OCR_CHARS):
    """DocVQA's own OCR lines in reading order, cut at a word boundary within max_chars."""
    text = " ".join(" ".join(line["text"] for line in ocr_results["lines"]).split())
    return text if len(text) <= max_chars else text[:max_chars + 1].rsplit(" ", 1)[0]


def _docvqa_ocr(split):
    """One 'ocr' sample per unique DocVQA page, target = the dataset's OCR text (no extra labels needed)."""
    ds = load_dataset(DOCVQA, split=split).select_columns(["ocr_results", "other_metadata"])
    images = _HFImages(DOCVQA, split)
    items, seen = [], set()
    for i, row in enumerate(ds):
        page = row["other_metadata"]["image"]
        text = _ocr_text(row["ocr_results"])
        if page in seen or not text:
            continue
        seen.add(page)
        items.append(dict(uid=f"dococr:{page}", task="dococr", image_ref=(images, i), prompt=OCR_PROMPT,
                          answer=text, refs=[text]))
    return items


def _coco_path(coco_root, row):
    """Karpathy rows name 2014 files; COCO 2017 holds the same images as <cocoid:012d>.jpg in train2017/val2017."""
    p2014 = os.path.join(coco_root, row["filepath"], row["filename"])
    if os.path.exists(p2014):
        return p2014
    for d in ("train2017", "val2017"):
        p = os.path.join(coco_root, d, f"{row['cocoid']:012d}.jpg")
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"COCO image {row['cocoid']} not found under {coco_root} (tried 2014 and 2017 layouts)")


def _coco(splits, mode, coco_root, seed):
    rng = random.Random(seed)
    items = []
    for split in splits:
        for row in load_dataset(COCO_KARPATHY, split=split):
            caps = [c.strip() for c in row["sentences"]]
            items.append(dict(
                uid=f"coco:{row['cocoid']}", task="coco",
                image_ref=_coco_path(coco_root, row),
                prompt=CAPTION_PROMPT,
                # One fixed caption per image so teacher and student see identical text.
                answer=rng.choice(caps) if mode == "train" else None,
                refs=caps,
            ))
    return items


def _pope():
    ds = load_dataset(POPE, split="test").remove_columns("image")
    images = _HFImages(POPE, "test")
    return [dict(uid=f"pope:{row['id']}", task="pope", image_ref=(images, i),
                 prompt=VQA_PROMPT.format(question=row["question"].strip()), answer=None,
                 refs=[row["answer"].strip().lower(), row["category"]])  # [gold yes/no, POPE category]
            for i, row in enumerate(ds)]


def _chartqa():
    ds = load_dataset(CHARTQA, split="test").remove_columns("image")
    images = _HFImages(CHARTQA, "test")
    return [dict(uid=f"chartqa:{i}", task="chartqa", image_ref=(images, i),
                 prompt=VQA_PROMPT.format(question=row["question"].strip()), answer=None, refs=[row["answer"]])
            for i, row in enumerate(ds)]


def _okvqa():
    ds = load_dataset(OKVQA, split="val2014").remove_columns("image")
    images = _HFImages(OKVQA, "val2014")
    return [dict(uid=f"okvqa:{row['question_id']}", task="okvqa", image_ref=(images, i),
                 prompt=VQA_PROMPT.format(question=row["question"].strip()), answer=None, refs=row["answers"])
            for i, row in enumerate(ds)]


def _gqa():
    image_ids = load_dataset(GQA, "testdev_balanced_images", split="testdev").remove_columns("image")["id"]
    index = {img: i for i, img in enumerate(image_ids)}
    images = _HFImages(GQA, "testdev", "testdev_balanced_images")
    qs = load_dataset(GQA, "testdev_balanced_instructions", split="testdev").select_columns(
        ["id", "imageId", "question", "answer"])
    items = [dict(uid=f"gqa:{row['id']}", task="gqa", image_ref=(images, index[row["imageId"]]),
                  prompt=VQA_PROMPT.format(question=row["question"].strip()), answer=None, refs=[row["answer"]])
             for row in qs]
    return random.Random(0).sample(items, GQA_QUESTIONS)  # fixed subset, same for every model


def _subsample(items, n, seed):
    if n is None or n >= len(items):
        return items
    return random.Random(seed).sample(items, n)


def build_train_items(data_cfg):
    """data_cfg: {seed, coco_root, textvqa: N|null, docvqa: N|null, coco: N|null, docvqa_ocr: N|null}
    (null = all, 0 = skip; docvqa_ocr defaults to 0 so older configs and their teacher targets are unchanged)."""
    seed = data_cfg.get("seed", 0)
    items = []
    if data_cfg.get("textvqa", None) != 0:
        items += _subsample(_textvqa("train", "train"), data_cfg.get("textvqa"), seed)
    if data_cfg.get("docvqa", None) != 0:
        items += _subsample(_docvqa("train", "train"), data_cfg.get("docvqa"), seed)
    if data_cfg.get("coco", None) != 0:
        items += _subsample(_coco(["train", "restval"], "train", data_cfg["coco_root"], seed), data_cfg.get("coco"), seed)
    if data_cfg.get("docvqa_ocr", 0) != 0:
        items += _subsample(_docvqa_ocr("train"), data_cfg.get("docvqa_ocr"), seed)
    random.Random(seed).shuffle(items)
    return items


def build_eval_items(task, coco_root=None, limit=None):
    if task == "textvqa":
        items = _textvqa("validation", "eval")
    elif task == "docvqa":
        items = _docvqa("validation", "eval")
    elif task == "coco":
        items = _coco(["test"], "eval", coco_root, seed=0)
    elif task == "pope":
        items = _pope()
    elif task == "chartqa":
        items = _chartqa()
    elif task == "gqa":
        items = _gqa()
    elif task == "okvqa":
        items = _okvqa()
    elif task == "dococr":  # long-output reading test: first DOCOCR_PAGES validation pages, no model trained on them
        items = [dict(it, answer=None) for it in _docvqa_ocr("validation")[:DOCOCR_PAGES]]
    else:
        raise ValueError(f"unknown task {task}")
    return items[:limit] if limit else items


class VLDataset(Dataset):
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        item = dict(self.items[i])
        ref = item.pop("image_ref")
        image = Image.open(ref) if isinstance(ref, str) else ref[0][ref[1]]
        item["image"] = image.convert("RGB")
        return item


def text_positions(input_ids, attention_mask, image_token_id):
    """Non-image, non-pad tokens (bos + prompt + '\\n' + answer + eos): identical for teacher and student."""
    return attention_mask.bool() & (input_ids != image_token_id)


def answer_positions(labels):
    """Positions whose logits predict a supervised (answer) token, i.e. labels shifted left by one."""
    pos = torch.zeros_like(labels, dtype=torch.bool)
    pos[:, :-1] = labels[:, 1:] != -100
    return pos


def load_teacher_targets(teacher_dir, uid):
    task, key = uid.split(":", 1)
    # mmap: tensors the student does not use (e.g. hidden states for logit-only KD) are never read from disk.
    return torch.load(os.path.join(teacher_dir, task, f"{key}.pt"), map_location="cpu", mmap=True)


def make_train_collate(processor, teacher_dir=None, hidden_rows=None):
    """hidden_rows: which stored teacher layers to load (indices into the stored [L, N, H]); None = no hidden KD."""
    def collate(batch):
        enc = processor(
            text=["<image>" + b["prompt"] for b in batch], images=[b["image"] for b in batch],
            suffix=[b["answer"] for b in batch], return_tensors="pt", padding="longest",
            padding_side="right",  # HF forward uses arange positions, so pads must come last
        )
        enc["uids"] = [b["uid"] for b in batch]
        if teacher_dir is not None:
            # Teacher targets are stored per sample, already restricted to answer / text positions,
            # so concatenating them in batch order matches a row-major boolean-mask select on the student.
            t = [load_teacher_targets(teacher_dir, uid) for uid in enc["uids"]]
            enc["t_topk_val"] = torch.cat([x["topk_val"] for x in t])
            enc["t_topk_idx"] = torch.cat([x["topk_idx"] for x in t])
            if hidden_rows:
                enc["t_hidden"] = torch.cat([x["hidden"][hidden_rows] for x in t], dim=1)  # [L, N_txt, H]
        return enc

    return collate


def make_eval_collate(processor):
    def collate(batch):
        enc = processor(
            text=["<image>" + b["prompt"] for b in batch], images=[b["image"] for b in batch],
            return_tensors="pt", padding="longest", padding_side="left",  # generate() needs left padding
        )
        enc["meta"] = [{k: b[k] for k in ("uid", "task", "refs")} for b in batch]
        return enc

    return collate
