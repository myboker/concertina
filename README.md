# Concertina

Code for **Folding Language Models into Themselves**.

Concertina builds a compact student directly from the weights of a pretrained decoder.
Every group of N adjacent layers is replaced by one shared block that is executed N times.

- **Shared weight.** The shared weight W0 of each linear map is the weight of the first layer in the group.
- **Step corrections.** Every later loop step adds a rank-r correction initialized from the truncated SVD of the difference between its original layer and W0.
- **Per-token gate.** The gate mixes the corrections for each token and starts at the static assignment of one correction per step.
- **Per-step norms.** Every step keeps the RMSNorm weights of its original layer.

The folded model is then distilled from the original model.
Everything is in the single file `concertina.py`.

## Usage

```python
import torch
from transformers import AutoModelForCausalLM
from concertina import count_parameters, distill_loss, fold_model

teacher = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", torch_dtype=torch.bfloat16)
student = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", torch_dtype=torch.bfloat16)
fold_model(student, group=2, rank=64)       # fold every two adjacent layers in place
print(count_parameters(student) / 1e9)      # 2.27

# one distillation step on a batch of token ids
with torch.no_grad():
    t_logits = teacher(input_ids=ids).logits[:, :-1]
s_logits = student(input_ids=ids).logits[:, :-1]
loss = distill_loss(s_logits, t_logits, ids[:, 1:])   # KL + 0.25 * CE
loss.backward()
```

| Argument of `fold_model` | Meaning |
|---|---|
| `group` | Number of adjacent layers per shared block, N in the paper. |
| `rank` | Rank of each step correction. |
| `gate` | Mixes the corrections per token when True. When False, step t always uses its own correction, as in a static depth-wise LoRA. |

Every parameter of the folded student is trainable.
In the paper we train with AdamW, a peak learning rate of 3e-4, 500 warmup steps, cosine decay and weight decay 0.1.
Each loop step keeps the KV-cache slot of the layer it replaces, so `generate` works with the cache enabled.

## Self-Test

```bash
pip install -r requirements.txt
python concertina.py
```

The self-test folds a small randomly initialized Qwen3 model on CPU and checks four things:
- the fold reproduces the teacher exactly at full rank;
- folding reduces the parameter count;
- cached and uncached generation agree;
- gradients reach every trainable part.

It is tested with PyTorch 2.9 and Transformers 5.6.

## License

Apache License 2.0.
