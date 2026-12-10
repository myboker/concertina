<div align="center">

# Concertina

<a href="https://arxiv.org/abs/2611.18113"><img src="assets/badges/arxiv.svg" alt="arXiv: 2611.18113"></a> <a href="https://huggingface.co/myboker/Concertina-2.27B"><img src="assets/badges/hf.svg" alt="Hugging Face: Concertina-2.27B"></a> <a href="#load-the-released-model"><img src="assets/badges/quickstart.svg" alt="Quick Start"></a> <a href="LICENSE"><img src="assets/badges/license.svg" alt="License: Apache-2.0"></a>

</div>

Code and model release for *Folding Language Models into Themselves*, an exploration of looped language model architectures.

<p align="center">
  <img src="assets/overview.png" width="95%" alt="Overview of Concertina">
</p>

Concertina builds a compact student directly from the weights of a pretrained decoder. Every group of *N* adjacent layers is replaced by one shared block that is executed *N* times:

- **Shared weight.** The shared weight *W*<sub>0</sub> of each linear map is the weight of the first layer in the group.
- **Step corrections.** Every later loop step adds a rank-*r* correction initialized from the truncated SVD of the difference between its original layer and *W*<sub>0</sub>.
- **Per-token gate.** A softmax gate mixes the corrections for each token and starts at the static assignment of one correction per step.
- **Per-step norms.** Every step keeps the RMSNorm weights of its original layer.

The folded model is then distilled from the original model. Everything needed to fold and distill a decoder is in the single file `concertina.py`.

## Released model

[**`myboker/Concertina-2.27B`**](https://huggingface.co/myboker/Concertina-2.27B) folds every two adjacent layers of [`Qwen/Qwen3-4B`](https://huggingface.co/Qwen/Qwen3-4B) (*N* = 2, *r* = 64, 57% of teacher parameters) and is distilled from Qwen3-4B on 22B tokens:

| Model | Params | Tokens | base-7 | MMLU | Redux | Pro | GPQA | BBH | GSM8K | MATH |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B (teacher) | 4.02B | 36T | 0.630 | 0.671 | 0.720 | 0.404 | 0.379 | 0.505 | 0.879 | 0.566 |
| Qwen3-1.7B | 1.72B | 36T | 0.562 | **0.557** | **0.591** | 0.297 | 0.293 | 0.363 | 0.710 | 0.460 |
| [**Concertina-2.27B**](https://huggingface.co/myboker/Concertina-2.27B) | 2.27B | 22B | **0.580** | 0.556 | 0.587 | **0.301** | **0.308** | **0.400** | **0.788** | **0.498** |

`base-7` is the mean of ARC-Easy, ARC-Challenge, HellaSwag, PIQA, OpenBookQA, WinoGrande and LAMBADA. Tokens are pretraining tokens for the Qwen3 models and distillation tokens for Concertina.

## Load the released model

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

repo = "myboker/Concertina-2.27B"
tokenizer = AutoTokenizer.from_pretrained(repo, trust_remote_code=True)
model = AutoModelForCausalLM.from_pretrained(
    repo, trust_remote_code=True, dtype=torch.bfloat16, device_map="auto"
)

inputs = tokenizer("The capital of France is", return_tensors="pt").to(model.device)
out = model.generate(**inputs, max_new_tokens=32, do_sample=False)
print(tokenizer.decode(out[0], skip_special_tokens=True))
```

Versions of `transformers` older than 4.56 take `torch_dtype` instead of `dtype`. Generation with the KV cache enabled is supported, since every loop step keeps the cache slot of the layer it replaces.

## Fold and distill a model

```python
import torch
from transformers import AutoModelForCausalLM
from concertina import count_parameters, distill_loss, fold_model

teacher = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16)
student = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B", dtype=torch.bfloat16)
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
| --- | --- |
| `group` | Number of adjacent layers per shared block, *N* in the paper |
| `rank` | Rank *r* of each step correction |
| `gate` | Mixes the corrections per token when `True`; when `False`, step *t* always uses its own correction, as in a static depth-wise LoRA |

Every parameter of the folded student is trainable. In the paper we train with AdamW, a peak learning rate of 3e-4, 500 warmup steps, cosine decay and weight decay 0.1.

## Self-test

```bash
python -m pip install -r requirements.txt
python concertina.py
```

The self-test folds a small randomly initialized Qwen3 model on CPU and checks four things:
- the fold reproduces the teacher exactly at full rank;
- folding reduces the parameter count;
- cached and uncached generation agree;
- gradients reach every trainable part.

It is tested with PyTorch 2.9 and Transformers 4.57 / 5.6.

## Citation

If you find this work useful, please cite:

```bibtex
@article{zhang2026folding,
  title   = {Folding Language Models into Themselves},
  author  = {Zhang, Ziyang and Jing, Yubin and Li, Yuyao and Wang, Haofan and Gong, Yichen},
  journal = {arXiv preprint arXiv:2611.18113},
  year    = {2026}
}
```
