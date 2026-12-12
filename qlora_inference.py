"""
Standalone Inference Module for LLaVA-1.5-7B QLoRA v2.1 (v2_1_final)
Usage (cho nhánh RAG + QLoRA):
    from qlora_inference import load_qlora_v2, diagnose_case
    model, processor = load_qlora_v2("/path/to/llava15_qlora_v2_1_adapter")
    result = diagnose_case(model, processor, clinical_text, image=pil_img_or_None, rag_context=top2_ctx)
"""
import re, torch
from PIL import Image
from transformers import AutoProcessor, LlavaForConditionalGeneration, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL_ID = "llava-hf/llava-1.5-7b-hf"
ACTIVE_DISEASES = ['chagas', 'dengue', 'histoplasmosis', 'hydatid', 'leishmaniasis', 'malaria', 'mucormycosis', 'tuberculosis', 'zika']

def load_qlora_v2(adapter_dir):
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float16,
    )
    processor = AutoProcessor.from_pretrained(adapter_dir)
    base_model = LlavaForConditionalGeneration.from_pretrained(
        BASE_MODEL_ID, quantization_config=bnb_config, device_map="auto"
    )
    model = PeftModel.from_pretrained(base_model, adapter_dir)
    model.eval()
    model.config.use_cache = True
    return model, processor

def parse_diagnosis(text, diseases=ACTIVE_DISEASES):
    parts = re.split(r"\[?Final Diagnosis\]?\s*[:\-\n]*", str(text), flags=re.IGNORECASE)
    if len(parts) > 1:
        tail = parts[-1].strip().lower()
        hits = [(tail.find(d), d) for d in diseases if d in tail]
        return min(hits)[1] if hits else "unknown"
    low = str(text).lower()
    hits = [(low.rfind(d), d) for d in diseases if d in low]
    return max(hits)[1] if hits else "unknown"

def _closed_set_fallback(model, processor, prompt_str, raw_output, img=None, diseases=ACTIVE_DISEASES):
    expl = re.split(r"\[?Final Diagnosis\]?", str(raw_output), flags=re.IGNORECASE)[0].strip() or str(raw_output).strip()
    prefix = f"{prompt_str}{expl}\n\n[Final Diagnosis]\n"
    p_len = (processor(text=prefix, images=img, return_tensors="pt") if img is not None else processor(text=prefix, return_tensors="pt"))["input_ids"].shape[1]
    best_d, best_nll = diseases[0], float("inf")
    with torch.inference_mode():
        for d in diseases:
            full_s = f"{prefix}{d}"
            enc = (processor(text=full_s, images=img, return_tensors="pt") if img is not None else processor(text=full_s, return_tensors="pt")).to(model.device)
            labels = enc["input_ids"].clone()
            labels[:, :min(p_len, labels.shape[1] - 1)] = -100
            nll = model(**enc, labels=labels, use_cache=False).loss.item()
            if nll < best_nll:
                best_nll, best_d = nll, d
    return best_d

def diagnose_case(model, processor, clinical_text, image=None, rag_context="", max_new_tokens=180, use_closed_set_fallback=True):
    d_str = ", ".join(ACTIVE_DISEASES)
    rag_block = f"### Retrieved Reference Cases:\n{rag_context[:1200].strip()}\n\n" if rag_context else ""
    has_img = image is not None
    if has_img:
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")
        prompt_str = (
            f"USER: <image>\nYou are a clinical reasoning assistant. Carefully analyze the patient medical image "
            f"and clinical narrative, explain the key supporting evidence, and diagnose strictly within [{d_str}].\n\n"
            f"{rag_block}### Clinical Case:\n{str(clinical_text)[:2200]}\n\n"
            f"Respond strictly using the tags [Explanation] and [Final Diagnosis].\nASSISTANT: "
        )
        inputs = processor(text=prompt_str, images=image, return_tensors="pt").to(model.device)
    else:
        prompt_str = (
            f"USER: You are a clinical reasoning assistant. Carefully analyze the clinical narrative "
            f"(no medical image is available for this case), explain the key supporting evidence, "
            f"and diagnose strictly within [{d_str}].\n\n"
            f"{rag_block}### Clinical Case:\n{str(clinical_text)[:2200]}\n\n"
            f"Respond strictly using the tags [Explanation] and [Final Diagnosis].\nASSISTANT: "
        )
        inputs = processor(text=prompt_str, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        gen_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, use_cache=True)
    raw = processor.decode(gen_ids[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
    raw_pred = parse_diagnosis(raw)
    final_pred = _closed_set_fallback(model, processor, prompt_str, raw, img=image) if (use_closed_set_fallback and raw_pred == "unknown") else raw_pred
    return {
        "pred_label": final_pred,
        "raw_pred": raw_pred,
        "used_fallback": final_pred != raw_pred,
        "raw_output": raw,
        "mode": "multimodal" if has_img else "text_only",
    }
