# Multimodal Infectious-Disease Diagnosis with LLaVA-1.5-7B, QLoRA and RAG

A course project at the Vietnamese-German University (VGU), Dec 2026, built by a team of five.
The system reads a clinical case report (text, and a medical image when there is one), picks one of **9 infectious diseases**, and explains its reasoning in plain clinical language.

**Diseases:** Chagas, dengue, histoplasmosis, hydatid disease, leishmaniasis, malaria, mucormycosis, tuberculosis, Zika.

## Results

Validation: 39 real multimodal cases (100% real images, no article overlap with training). Pilot: 16 cases from articles fully locked out of training and validation (7 with images, 9 text-only).

| Model | Validation accuracy | Validation macro-F1 | Pilot accuracy (16 unseen cases) |
| --- | --- | --- | --- |
| LLaVA-1.5-7B, zero-shot | 2.6% (1/39) | 0.01 | 18.8% |
| + our QLoRA adapter (v2.1), raw output | 71.8% (28/39) | 0.69 | – |
| + QLoRA v2.1 with closed-set fallback | **74.4% (29/39)** | 0.66 | 37.5% |

Notes for reading these numbers:
- The validation set is imbalanced (22 of 39 cases are tuberculosis), so macro-F1 is the fairer summary; per-class results are in the notebook.
- Generalisation to unseen, partly text-only cases is still weak (37.5% on the pilot set), and the model leans towards dengue on text-only cases.
- All results above are **without RAG context** (`use_rag_context = False`). The inference module already accepts retrieved cases through `rag_context`; combining the two branches is the next step.
- The closed-set fallback raises accuracy but slightly lowers macro-F1, because mean per-token NLL favours longer disease names.

The fine-tuned model also returns a structured explanation before its final answer, which the team audited for format errors, out-of-scope labels, leaked diagnosis terms and self-contradictions.

## Pipeline

```mermaid
flowchart LR
A[MultiCaRe case reports] --> B[Filtering and label verification<br/>943 → 518 cases]
B --> C[Leakage control<br/>mask diagnosis terms]
C --> D[Reference explanations<br/>Stage A / Stage B + audit]
D --> E[QLoRA fine-tuning<br/>LLaVA-1.5-7B, 4-bit]
C --> F[RAG retrieval corpus]
F --> G[Inference module<br/>case + top retrieved cases]
E --> G
G --> H[Evaluation<br/>zero-shot vs QLoRA]
```

1. **Data curation and label verification.** Case reports come from the open MultiCaRe dataset. Candidate cases were filtered from 943 to 518, and each disease label was checked with an evidence score, with uncertain cases flagged for manual review.
2. **Label-leakage control.** Diagnosis terms are masked and sentences that give the answer away are dropped, so the model has to reason from symptoms, labs and images.
3. **Reasoning supervision.** Reference explanations were written in two stages and audited before training.
4. **QLoRA fine-tuning.** LLaVA-1.5-7B is loaded in 4-bit NF4 (double quantization, fp16 compute). LoRA adapters (r = 16, alpha = 32) target the q, k, v, o, gate, up and down projections by name, which covers all seven linear layers of the language model and the q/k/v attention projections of the frozen CLIP vision encoder: 42,336,256 trainable parameters (39,976,960 in the language model + 2,359,296 in CLIP), 0.60% of the model. Training uses loss masking (only the answer tokens count) and modality dropout, and ran on a single NVIDIA L4 GPU.
5. **Retrieval-augmented generation (separate branch).** A corpus of 1,170 verified cases is embedded with Qwen3-Embedding-0.6B and searched with a FAISS index, excluding articles from the test set. On 10 test queries the top retrieved case had the correct disease in 6 of 10 queries (precision@5 0.36). It is not yet wired into the evaluated model above.
6. **Evaluation.** The zero-shot baseline is the same base model with the adapter switched off and a fair prompt written for an untuned model; both models use greedy decoding and are compared on the validation set and on the unseen pilot set.

## Team

Built by a team of five at VGU: **Nguyen Huu Hieu** ([@1N2H](https://github.com/1N2H)), Khang, Lộc, Bách and Ngọc.

- **Nguyen Huu Hieu:** model architecture, QLoRA fine-tuning and the inference module.
- **Rest of the team:** data curation and label verification, leakage control, reference explanations and audit, RAG retrieval and evaluation.

## Using the inference module

```python
from qlora_inference import load_qlora_v2, diagnose_case

model, processor = load_qlora_v2("path/to/llava15_qlora_v2_1_adapter")
result = diagnose_case(model, processor, clinical_text, image=pil_image_or_None, rag_context=top2_context)
print(result)  # structured explanation + final diagnosis
```

## Repository contents

- [`v2_1_(Final_Production).ipynb`](v2_1_%28Final_Production%29.ipynb) – full training and evaluation notebook (v2.1): data loading and leakage locks, data funnel and train/val split, QLoRA setup and training, evaluation, reasoning audit, and export of the inference module. Each step is documented in English with its owner; code comments and printed logs are in Vietnamese.
- [`qlora_inference.py`](qlora_inference.py) – standalone inference module used by the RAG branch.

## Data note

The patient case data is not included. MultiCaRe is an open dataset of case reports from PubMed Central; see its own license and download it from the original source.
