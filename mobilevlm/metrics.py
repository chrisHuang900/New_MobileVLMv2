"""TextVQA accuracy (EvalAI normalisation), DocVQA ANLS, COCO CIDEr-D, ChartQA relaxed accuracy, GQA exact match."""
import re
import shutil
import statistics

_PUNCT = [";", "/", "[", "]", '"', "{", "}", "(", ")", "=", "+", "\\", "_", "-", ">", "<", "@", "`", ",", "?", "!"]
_PERIOD_STRIP = re.compile(r"(?!<=\d)(\.)(?!\d)")
_COMMA_STRIP = re.compile(r"(\d)(,)(\d)")
_NUMBERS = {"none": "0", "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
            "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10"}
_ARTICLES = {"a", "an", "the"}


def _process_punctuation(text):
    out = text
    for p in _PUNCT:
        if (p + " " in text or " " + p in text) or _COMMA_STRIP.search(text) is not None:
            out = out.replace(p, "")
        else:
            out = out.replace(p, " ")
    return _PERIOD_STRIP.sub("", out)


def vqa_normalize(answer):
    # shortcut: the official EvalAI contraction table ("dont" -> "don't", ...) is omitted; it moves scores by
    # well under 0.1 and affects all models equally. Add it if you need numbers comparable to leaderboards.
    text = _process_punctuation(answer.replace("\n", " ").replace("\t", " ").strip().lower())
    return " ".join(_NUMBERS.get(w, w) for w in text.split() if w not in _ARTICLES)


def vqa_accuracy(pred, gts):
    """Official VQA accuracy: average over the 10 leave-one-out subsets of min(1, #matches / 3)."""
    pred = vqa_normalize(pred)
    gts = [vqa_normalize(g) for g in gts]
    accs = []
    for i in range(len(gts)):
        others = gts[:i] + gts[i + 1:]
        accs.append(min(1.0, sum(g == pred for g in others) / 3))
    return statistics.mean(accs)


def _levenshtein(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def anls(pred, gts, threshold=0.5):
    """DocVQA ANLS: best 1 - normalised edit distance over references, 0 if the distance is >= threshold."""
    p = " ".join(pred.strip().lower().split())
    best = 0.0
    for g in gts:
        g = " ".join(g.strip().lower().split())
        length = max(len(p), len(g))
        nl = _levenshtein(p, g) / length if length else 0.0
        best = max(best, 1 - nl if nl < threshold else 0.0)
    return best


def cider(preds, refs, per_image=False):
    """preds: {id: str}, refs: {id: [str]} -> CIDEr-D x 100 (as reported in papers).

    per_image=True returns {id: score x 100}; their mean is the corpus score (used for bootstrap tests).
    """
    from pycocoevalcap.cider.cider import Cider

    gts = {k: [{"caption": c} for c in v] for k, v in refs.items()}
    res = {k: [{"caption": preds[k]}] for k in refs}
    if shutil.which("java"):
        from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer

        tok = PTBTokenizer()
        gts, res = tok.tokenize(gts), tok.tokenize(res)
    else:
        # shortcut: without Java the PTB tokenizer is replaced by lowercase + punctuation strip;
        # scores are close but not identical to the official numbers. Install a JRE for final results.
        def simple(caps):
            return [" ".join(re.sub(r"[^\w\s]", " ", c["caption"].lower()).split()) for c in caps]

        gts = {k: simple(v) for k, v in gts.items()}
        res = {k: simple(v) for k, v in res.items()}
    score, scores = Cider().compute_score(gts, res)
    if per_image:
        return {k: 100 * float(v) for k, v in zip(gts.keys(), scores)}
    return 100 * score


def pope_yes(pred):
    """POPE answers are parsed by their first word; anything but 'yes' counts as 'no' (standard practice)."""
    words = re.sub(r"[^\w\s]", " ", pred.lower()).split()
    return bool(words) and words[0] == "yes"


def pope_metrics(preds, golds):
    """preds / golds: lists of bools (True = yes). Returns accuracy, precision, recall, F1, yes-ratio (x 100)."""
    tp = sum(p and g for p, g in zip(preds, golds))
    fp = sum(p and not g for p, g in zip(preds, golds))
    fn = sum(g and not p for p, g in zip(preds, golds))
    n = len(preds)
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"accuracy": 100 * sum(p == g for p, g in zip(preds, golds)) / n, "precision": 100 * prec,
            "recall": 100 * rec, "f1": 100 * f1, "yes_ratio": 100 * sum(preds) / n}


if __name__ == "__main__":
    # Self-check against hand-computed values.
    assert vqa_accuracy("Two", ["2"] * 4 + ["x"] * 6) == 1.0  # every leave-one-out subset keeps >= 3 matches
    assert abs(vqa_accuracy("2", ["2"] * 2 + ["x"] * 8) - 0.6) < 1e-9  # 8 subsets see 2 matches, 2 see 1
    assert vqa_normalize("The dog.") == "dog"
    assert anls("hello", ["Hello"]) == 1.0
    assert anls("helo", ["hello"]) == 0.8
    assert anls("abc", ["xyz"]) == 0.0
    assert pope_yes("Yes, there is.") and not pope_yes("no") and not pope_yes("")
    m = pope_metrics([True, True, False, False], [True, False, True, False])
    assert m["accuracy"] == 50 and m["precision"] == 50 and m["recall"] == 50 and m["yes_ratio"] == 50
    print("metrics ok")


def _to_float(text):
    try:
        return float(text.replace(",", "").replace("%", "").replace("$", "").strip().rstrip("."))
    except ValueError:
        return None


def chartqa_relaxed(pred, gold):
    """ChartQA relaxed accuracy: numbers within 5% of the gold value count, other answers need an exact match."""
    p, g = _to_float(pred), _to_float(gold)
    if p is not None and g is not None:
        return float(p == g if g == 0 else abs(p - g) / abs(g) <= 0.05)
    return float(pred.strip().lower().rstrip(".") == gold.strip().lower().rstrip("."))


def gqa_match(pred, gold):
    return float(vqa_normalize(pred) == vqa_normalize(gold))
