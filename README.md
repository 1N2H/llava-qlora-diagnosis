# Multimodal Infectious-Disease Diagnosis with LLaVA-1.5-7B, QLoRA and RAG

A course project at the Vietnamese-German University (VGU), Dec 2026, built by a team of five.
The system reads a clinical case report (text, and a medical image when there is one), picks one of **9 infectious diseases**, and explains its reasoning in plain clinical language.

**Diseases:** Chagas, dengue, histoplasmosis, hydatid disease, leishmaniasis, malaria, mucormycosis, tuberculosis, Zika.

## Results

| Model | Accuracy on 39 real multimodal validation cases |
| --- | --- |
| LLaVA-1.5-7B, zero-shot | under 11% |
| LLaVA-1.5-7B + our QLoRA adapter (v2.1) | **about 74% (29/39)** |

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
4. **QLoRA fine-tuning.** LLaVA-1.5-7B is loaded in 4-bit NF4 (double quantization, fp16 compute). LoRA adapters sit on both the language model and CLIP's attention projections: 42.3M trainable parameters, 0.60% of the model. Training uses loss masking (only the answer tokens count) and modality dropout, and ran on a single NVIDIA L4 GPU.
5. **Retrieval-augmented generation.** A retrieval corpus of verified cases supplies the most similar past cases as extra context at inference time.
6. **Evaluation.** Zero-shot and fine-tuned models are compared on the same held-out validation cases, with a fair-prompt zero-shot baseline.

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

- [`v2_1_(Final_Production).ipynb`](v2_1_%28Final_Production%29.ipynb) – full training and evaluation notebook (v2.1): data loading and leakage locks, data funnel and train/val split, QLoRA setup and training, evaluation, reasoning audit, and export of the inference module. Notes in the notebook are in Vietnamese.
- [`qlora_inference.py`](qlora_inference.py) – standalone inference module used by the RAG branch.

## Data note

The patient case data is not included. MultiCaRe is an open dataset of case reports from PubMed Central; see its own license and download it from the original source.
