import torch
import torch.nn.functional as F


def topk_kl_loss(student_logits, t_topk_val, t_topk_idx, temperature):
    """KL(teacher || student) with the teacher stored as its top-k logits.

    The teacher is renormalised over its top-k tokens; the student uses its full-vocab
    log-softmax, so student mass outside the teacher's top-k is still penalised.
    student_logits: [N, V]; t_topk_val / t_topk_idx: [N, K].
    """
    t = temperature
    s_logp = F.log_softmax(student_logits.float() / t, dim=-1).gather(-1, t_topk_idx.long())
    t_logp = F.log_softmax(t_topk_val.float() / t, dim=-1)
    return (t_logp.exp() * (t_logp - s_logp)).sum(-1).mean() * (t * t)


def hidden_cosine_loss(student_hidden, teacher_hidden):
    """Mean (1 - cosine similarity) over layers and tokens. Both: [L, N, H].

    Cosine rather than MSE because Gemma2's residual stream has very large norms.
    """
    return (1 - F.cosine_similarity(student_hidden.float(), teacher_hidden.float(), dim=-1)).mean()
