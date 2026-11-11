"""Concertina: fold groups of adjacent decoder layers into shared looped blocks.

Each group of N adjacent layers of a pretrained decoder is replaced by one shared
block that is executed N times. Step t of the loop approximates layer t of the
group through

    W(x, t) = W0 + sum_k g_k(x, t) B_k A_k,    g(x, t) = softmax(x Wg[t] + b[t]),

where W0 is the weight of the first layer of the group, B_k A_k is a rank-r
correction initialized from the truncated SVD of W^(k) - W0, and g is a per-token
gate that starts at onehot(t). The first step uses W0 directly and carries no
correction. Every step also keeps its own RMSNorm weights.
"""
import copy
import inspect

import torch
import torch.nn as nn
import torch.nn.functional as F

PROJECTIONS = (
    ("self_attn", "q_proj"), ("self_attn", "k_proj"), ("self_attn", "v_proj"),
    ("self_attn", "o_proj"), ("mlp", "gate_proj"), ("mlp", "up_proj"), ("mlp", "down_proj"),
)
NORMS = (
    ("input_layernorm",), ("post_attention_layernorm",),
    ("self_attn", "q_norm"), ("self_attn", "k_norm"),
)


class _Step:
    """Index of the loop step that all step-dependent modules read."""
    value = 0


def _get(module, path):
    for name in path:
        module = getattr(module, name)
    return module


def _set(module, path, value):
    setattr(_get(module, path[:-1]), path[-1], value)


class StepRMSNorm(nn.Module):
    """RMSNorm with one weight vector per loop step."""

    def __init__(self, weights, eps):
        super().__init__()
        self.weight = nn.ParameterList([nn.Parameter(w.detach().clone()) for w in weights])
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (self.weight[_Step.value].float() * x).to(dtype)


class FoldedLinear(nn.Module):
    """Shared linear map W0 plus gated low-rank step corrections.

    Args:
        base: the linear layer whose weight becomes the shared weight W0.
        deltas: one entry per step, W^(k) - W0, or None for a step without correction.
        rank: rank r of each correction.
        gate: if False, step t always uses its own correction (static depth-wise LoRA).
        init_logit: gate bias on the own step at initialization.
    """

    def __init__(self, base, deltas, rank, gate=True, init_logit=8.0):
        super().__init__()
        self.base = base
        self.n_steps = len(deltas)
        self.gate = gate
        dtype = base.weight.dtype
        in_features = base.weight.shape[1]
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        for k, delta in enumerate(deltas):
            if delta is None:
                continue
            U, S, Vh = torch.linalg.svd(delta.float(), full_matrices=False)
            r = min(rank, S.numel())
            s = S[:r].sqrt()
            self.B[str(k)] = nn.Parameter((U[:, :r] * s).contiguous().to(dtype))
            self.A[str(k)] = nn.Parameter((s.unsqueeze(1) * Vh[:r]).contiguous().to(dtype))
        if gate:
            self.Wg = nn.ParameterList(
                [nn.Parameter(torch.zeros(in_features, self.n_steps, dtype=dtype))
                 for _ in range(self.n_steps)])
            self.gb = nn.ParameterList()
            for t in range(self.n_steps):
                b = torch.zeros(self.n_steps, dtype=dtype)
                b[t] = init_logit
                self.gb.append(nn.Parameter(b))

    def _correction(self, x, k):
        return (x @ self.A[str(k)].t()) @ self.B[str(k)].t()

    def forward(self, x):
        out = self.base(x)
        t = _Step.value
        if not self.gate:
            if str(t) in self.A:
                out = out + self._correction(x, t)
            return out
        logits = x @ self.Wg[t].to(x.dtype) + self.gb[t].to(x.dtype)
        g = torch.softmax(logits.float(), dim=-1).to(x.dtype)
        for key in self.A.keys():
            k = int(key)
            out = out + g[..., k:k + 1] * self._correction(x, k)
        return out


class LoopBlock(nn.Module):
    """Runs one shared decoder layer for N loop steps.

    Each step reuses the attention cache slot of the original layer it replaces, so
    generation with a KV cache stays correct.
    """

    def __init__(self, shared_layer, layer_ids, returns_tuple):
        super().__init__()
        self.shared = shared_layer
        self.layer_ids = list(layer_ids)
        self.returns_tuple = returns_tuple
        self.attention_type = getattr(shared_layer, "attention_type", "full_attention")

    def forward(self, hidden_states, *args, **kwargs):
        out = None
        for step, layer_id in enumerate(self.layer_ids):
            _Step.value = step
            self.shared.self_attn.layer_idx = layer_id
            out = self.shared(hidden_states, *args, **kwargs)
            hidden_states = out[0] if isinstance(out, tuple) else out
        if isinstance(out, tuple):
            return (hidden_states,) + tuple(out[1:])
        return (hidden_states,) if self.returns_tuple else hidden_states


class Passthrough(nn.Module):
    """Placeholder for a layer whose computation moved into a LoopBlock."""

    def __init__(self, attention_type, returns_tuple):
        super().__init__()
        self.attention_type = attention_type
        self.returns_tuple = returns_tuple

    def forward(self, hidden_states, *args, **kwargs):
        return (hidden_states,) if self.returns_tuple else hidden_states


def fold_group(layers, rank=64, gate=True, init_logit=8.0):
    """Build one shared layer that approximates `layers` in order."""
    shared = copy.deepcopy(layers[0])
    for path in PROJECTIONS:
        weights = [_get(layer, path).weight.data for layer in layers]
        w0 = weights[0]
        deltas = [None] + [w - w0 for w in weights[1:]]
        target = _get(shared, path)
        target.weight.data.copy_(w0)
        _set(shared, path, FoldedLinear(target, deltas, rank, gate=gate, init_logit=init_logit))
    eps = layers[0].input_layernorm.variance_epsilon
    for path in NORMS:
        _set(shared, path, StepRMSNorm([_get(layer, path).weight.data for layer in layers], eps))
    return shared


def _layers_return_tuple(model):
    """Whether this version of transformers expects decoder layers to return a tuple."""
    source = inspect.getsource(type(model.model).forward)
    return "layer_outputs[0]" in source


def fold_model(model, group=2, rank=64, gate=True, init_logit=8.0):
    """Fold every group of `group` adjacent decoder layers of a Qwen3-style model in place.

    Layers left over when the depth is not divisible by `group` are kept unchanged.
    Returns the model.
    """
    layers = model.model.layers
    n_layers = len(layers)
    returns_tuple = _layers_return_tuple(model)
    for start in range(0, n_layers - n_layers % group, group):
        originals = [layers[start + i] for i in range(group)]
        shared = fold_group(originals, rank=rank, gate=gate, init_logit=init_logit)
        layers[start] = LoopBlock(shared, range(start, start + group), returns_tuple)
        for i in range(1, group):
            attention_type = getattr(originals[i], "attention_type", "full_attention")
            layers[start + i] = Passthrough(attention_type, returns_tuple)
    for p in model.parameters():
        p.requires_grad_(True)
    return model


def count_parameters(model):
    """Number of unique parameters, counting tied embeddings once."""
    seen = set()
    total = 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total


def distill_loss(student_logits, teacher_logits, targets, lm_weight=0.25, chunk=1024):
    """Token-averaged KL(teacher || student) plus lm_weight times next-token cross-entropy.

    Logits are (batch, seq, vocab) already aligned with `targets` (batch, seq).
    """
    vocab = student_logits.size(-1)
    s_all = student_logits.reshape(-1, vocab)
    t_all = teacher_logits.reshape(-1, vocab)
    targets = targets.reshape(-1)
    n = s_all.size(0)
    kl = s_all.new_zeros((), dtype=torch.float32)
    ce = s_all.new_zeros((), dtype=torch.float32)
    for c in range(0, n, chunk):
        s = s_all[c:c + chunk].float()
        t = t_all[c:c + chunk].float()
        kl = kl + F.kl_div(F.log_softmax(s, -1), F.softmax(t, -1), reduction="sum")
        ce = ce + F.cross_entropy(s, targets[c:c + chunk], reduction="sum")
    return kl / n + lm_weight * ce / n


def _self_test():
    """Fold a small random Qwen3 on CPU and check exactness, size, KV cache and gradients."""
    from transformers import Qwen3Config, Qwen3ForCausalLM

    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=128, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                      max_position_embeddings=64, tie_word_embeddings=True)
    teacher = Qwen3ForCausalLM(cfg).eval()
    ids = torch.randint(0, 128, (2, 16))

    exact = fold_model(copy.deepcopy(teacher), group=2, rank=128, init_logit=60.0).eval()
    with torch.no_grad():
        diff = (teacher(input_ids=ids).logits - exact(input_ids=ids).logits).abs().max().item()
    assert diff < 1e-3, diff

    student = fold_model(copy.deepcopy(teacher), group=2, rank=4)
    assert count_parameters(student) < count_parameters(teacher)

    student.eval()
    with torch.no_grad():
        a = student.generate(ids[:1, :8], max_new_tokens=8, do_sample=False, use_cache=True)
        b = student.generate(ids[:1, :8], max_new_tokens=8, do_sample=False, use_cache=False)
    assert torch.equal(a, b)

    student.train()
    with torch.no_grad():
        t_logits = teacher(input_ids=ids).logits[:, :-1]
    distill_loss(student(input_ids=ids).logits[:, :-1], t_logits, ids[:, 1:]).backward()
    names = [n for n, p in student.named_parameters() if p.grad is not None and p.grad.abs().sum() > 0]
    for part in (".base.weight", ".A.1", ".B.1", ".Wg.", "layernorm.weight"):
        assert any(part in n for n in names), part
    print("all checks passed")


if __name__ == "__main__":
    _self_test()
