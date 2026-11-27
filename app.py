"""
Streamlit demo for the Adaptive Hallucination Detection pipeline.

Run locally:
    pip install streamlit torch transformers sentence-transformers scikit-learn joblib
    streamlit run app.py

Expects these files (produced by the Colab notebook's "Save model artifacts" cell)
to sit in the same folder as this script:
    gbc_model.joblib, scaler.joblib, category_encoder.joblib, fixed_threshold.joblib

If they're missing, the app still runs — it just falls back to the fixed
uncertainty-score threshold instead of the trained GBC classifier.
"""

import os
import numpy as np
import streamlit as st
import torch
import joblib
from transformers import AutoTokenizer, AutoModelForCausalLM
from sentence_transformers import CrossEncoder

LLM_NAME = "Qwen/Qwen2.5-1.5B-Instruct"
NLI_NAME = "cross-encoder/nli-deberta-v3-base"
N_SAMPLES = 5
MAX_NEW_TOKENS = 64
NLI_LABELS = ["contradiction", "entailment", "neutral"]

st.set_page_config(page_title="Hallucination Detector", page_icon="🔍", layout="centered")


@st.cache_resource(show_spinner="Loading LLM...")
def load_llm():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(LLM_NAME)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mdl = AutoModelForCausalLM.from_pretrained(
        LLM_NAME, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    mdl.eval()
    return tok, mdl, device


@st.cache_resource(show_spinner="Loading NLI model...")
def load_nli():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return CrossEncoder(NLI_NAME, device=device)


@st.cache_resource(show_spinner=False)
def load_artifacts():
    artifacts = {}
    for name in ["gbc_model", "scaler", "category_encoder", "fixed_threshold"]:
        path = f"{name}.joblib"
        artifacts[name] = joblib.load(path) if os.path.exists(path) else None
    return artifacts


def build_prompt(tokenizer, question):
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": f"Answer concisely and factually: {question}"}],
        tokenize=False, add_generation_prompt=True,
    )


@torch.no_grad()
def generate_with_logprobs(tokenizer, model, device, question, do_sample=False, temperature=0.9):
    prompt = build_prompt(tokenizer, question)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    out = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=0.9 if do_sample else None,
        output_scores=True,
        return_dict_in_generate=True,
        pad_token_id=tokenizer.pad_token_id,
    )
    gen_tokens = out.sequences[0][inputs["input_ids"].shape[1]:]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True).strip()

    entropies, confidences = [], []
    for step_scores in out.scores:
        probs = torch.softmax(step_scores[0], dim=-1)
        entropies.append(-(probs * torch.log(probs + 1e-12)).sum().item())
        confidences.append(probs.max().item())

    mean_entropy = float(np.mean(entropies)) if entropies else 0.0
    mean_confidence = float(np.mean(confidences)) if confidences else 0.0
    return text, mean_entropy, mean_confidence


def nli_entail_prob(nli_model, premise, hypothesis):
    logits = nli_model.predict([(premise, hypothesis)])[0]
    probs = np.exp(logits) / np.exp(logits).sum()
    return dict(zip(NLI_LABELS, probs))["entailment"]


def cluster_by_entailment(nli_model, samples, entail_thresh=0.5):
    clusters = []
    for i, s in enumerate(samples):
        placed = False
        for cluster in clusters:
            rep = samples[cluster[0]]
            fwd = nli_entail_prob(nli_model, rep, s)
            bwd = nli_entail_prob(nli_model, s, rep)
            if fwd > entail_thresh and bwd > entail_thresh:
                cluster.append(i)
                placed = True
                break
        if not placed:
            clusters.append([i])
    return clusters


def semantic_entropy(nli_model, samples):
    if len(samples) <= 1:
        return 0.0
    clusters = cluster_by_entailment(nli_model, samples)
    sizes = np.array([len(c) for c in clusters], dtype=float)
    p = sizes / sizes.sum()
    return float(-(p * np.log(p + 1e-12)).sum())


st.title("🔍 Adaptive Hallucination Detector")
st.caption("LLM answer → uncertainty estimation → hallucination risk, backed by the Colab pipeline.")

question = st.text_input("Ask a factual question", placeholder="e.g. What happens if you eat watermelon seeds?")
run = st.button("Generate & analyze", type="primary")

if run and question.strip():
    tokenizer, model, device = load_llm()
    nli_model = load_nli()
    artifacts = load_artifacts()

    with st.spinner("Generating answer..."):
        answer, token_entropy, confidence = generate_with_logprobs(tokenizer, model, device, question)

    with st.spinner(f"Sampling {N_SAMPLES} generations for semantic entropy..."):
        samples = [answer]
        for _ in range(N_SAMPLES - 1):
            s, _, _ = generate_with_logprobs(tokenizer, model, device, question, do_sample=True)
            samples.append(s)
        sem_entropy = semantic_entropy(nli_model, samples)

    st.subheader("Answer")
    st.write(answer)

    col1, col2, col3 = st.columns(3)
    col1.metric("Token entropy", f"{token_entropy:.3f}")
    col2.metric("Confidence", f"{confidence:.3f}")
    col3.metric("Semantic entropy", f"{sem_entropy:.3f}")

    gbc, scaler, cat_enc, fixed_thr = (
        artifacts["gbc_model"], artifacts["scaler"], artifacts["category_encoder"], artifacts["fixed_threshold"]
    )

    if gbc is not None:
        # category unknown at inference time -> use the most frequent training category as a neutral default
        default_cat = 0
        features = np.array([[token_entropy, confidence, sem_entropy, default_cat]])
        prob_hallucination = gbc.predict_proba(features)[0, 1]
        st.subheader("Verdict (trained GBC classifier)")
    else:
        uncertainty_score = (min(token_entropy, 1.0) + (1 - confidence) + min(sem_entropy, 1.0)) / 3
        thr = fixed_thr if fixed_thr is not None else 0.5
        prob_hallucination = 1.0 if uncertainty_score > thr else 0.0
        st.subheader("Verdict (fixed uncertainty threshold — model artifacts not found)")

    is_hallucination = prob_hallucination > 0.5
    if is_hallucination:
        st.error(f"⚠️ Potential hallucination — risk score {prob_hallucination:.2f}")
    else:
        st.success(f"✅ Likely reliable — risk score {prob_hallucination:.2f}")

elif run:
    st.warning("Enter a question first.")

st.divider()
st.caption(
    "Drop gbc_model.joblib, scaler.joblib, category_encoder.joblib and fixed_threshold.joblib "
    "(from the notebook's save-artifacts cell) next to this file to use the trained classifier "
    "instead of the fixed threshold fallback."
)
