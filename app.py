import time
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
import streamlit as st
from transformers import AutoTokenizer, AutoModel

st.set_page_config(page_title="Urdu Podcast Emotion Analyzer", layout="wide")

# Color palette for the 7 emotion classes
EMO_COLORS = {
    "neutral":  "#9E9E9E",
    "anger":    "#D62728",
    "happy":    "#2CA02C",
    "sad":      "#1F77B4",
    "disgust":  "#9467BD",
    "surprise": "#FF7F0E",
    "fear":     "#8C564B",
}


class EmotionMLP(nn.Module):
    def __init__(self, input_dim, num_classes, dropout=0.35):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, num_classes),
        )

    def forward(self, x):
        return self.net(x)


@st.cache_resource(show_spinner="Loading multilingual MiniLM encoder and emotion classifier (cached once)...")
def load_pipeline(bundle_path="streamlit_emotion_bundle.pt"):
    bundle = torch.load(bundle_path, map_location="cpu", weights_only=False)
    tokenizer = AutoTokenizer.from_pretrained(bundle["encoder_name"])
    encoder = AutoModel.from_pretrained(bundle["encoder_name"]).to("cpu").eval()

    classifier = EmotionMLP(
        input_dim=bundle["input_dim"],
        num_classes=bundle["num_classes"],
        dropout=bundle["dropout"],
    ).to("cpu")
    classifier.load_state_dict(bundle["model_state_dict"])
    classifier.eval()

    return tokenizer, encoder, classifier, bundle


def predict_episode(df_in, tokenizer, encoder, classifier, bundle, batch_size=16):
    texts = df_in["transcript"].fillna("").astype(str).tolist()
    n = len(texts)
    vecs = []

    progress = st.progress(0, text="Encoding Urdu podcast clips on CPU...")
    with torch.no_grad():
        for i in range(0, n, batch_size):
            batch_texts = texts[i : i + batch_size]
            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            )
            token_emb = encoder(**enc).last_hidden_state
            mask = enc["attention_mask"].unsqueeze(-1).float()
            mean_vec = (token_emb * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-9)
            vecs.append(mean_vec.numpy())

            done = min(i + batch_size, n)
            progress.progress(done / n, text=f"Encoding clips: {done}/{n}")

    X = np.vstack(vecs).astype(np.float32)
    scale = np.where(bundle["scaler_scale"] == 0, 1.0, bundle["scaler_scale"])
    X_std = (X - bundle["scaler_mean"]) / scale

    progress.progress(0.98, text="Predicting clip emotions...")
    with torch.no_grad():
        logits = classifier(torch.tensor(X_std, dtype=torch.float32))
        probs = F.softmax(logits, dim=-1).numpy()

    classes = bundle["classes"]
    pred_idx = probs.argmax(axis=1)
    pred_labels = [classes[idx] for idx in pred_idx]
    pred_conf = probs.max(axis=1)

    progress.progress(1.0, text="Done!")
    return pred_labels, pred_conf, probs


# --- UI Header ---
st.title("Urdu Podcast Emotion & Time-Trend Analyzer")
st.markdown(
    "Upload a transcribed podcast episode CSV containing at least **`start_s`** and **`transcript`** columns. "
    "The app runs `paraphrase-multilingual-MiniLM-L12-v2` + a Focal-Loss / Class-Balanced PyTorch MLP trained on human annotations."
)

uploaded_file = st.file_uploader("Upload Episode CSV", type=["csv"])

if uploaded_file is not None:
    try:
        df_ep = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Could not read the uploaded CSV file: {e}")
        st.stop()

    # Validate mandatory columns
    required_cols = {"start_s", "transcript"}
    missing_cols = required_cols - set(df_ep.columns)
    if missing_cols:
        st.error(
            f"Missing required column(s): **{', '.join(sorted(missing_cols))}**. "
            f"Found columns: `{list(df_ep.columns)}`. "
            "Please upload a CSV containing at least `start_s` and `transcript`."
        )
        st.stop()

    df_ep = df_ep.copy()
    df_ep["start_s"] = pd.to_numeric(df_ep["start_s"], errors="coerce")
    if df_ep["start_s"].isna().all():
        st.error("The `start_s` column contains no valid numeric timestamps.")
        st.stop()

    df_ep = df_ep.dropna(subset=["start_s"]).sort_values("start_s").reset_index(drop=True)
    if len(df_ep) == 0:
        st.error("The uploaded CSV contains 0 valid clips.")
        st.stop()

    # Load cached models and run inference
    tokenizer, encoder, classifier, bundle = load_pipeline()
    t0 = time.time()
    pred_labels, pred_conf, probs = predict_episode(df_ep, tokenizer, encoder, classifier, bundle)
    elapsed = time.time() - t0

    df_ep["start_min"] = df_ep["start_s"] / 60.0
    df_ep["bin_5m"] = (np.floor(df_ep["start_min"] / 5.0) * 5).astype(int)
    df_ep["predicted_emotion"] = pred_labels
    df_ep["confidence"] = np.round(pred_conf, 4)

    # KPI Summary Row
    non_neutral = df_ep[df_ep["predicted_emotion"] != "neutral"]["predicted_emotion"]
    top_non_neutral = non_neutral.mode()[0] if len(non_neutral) > 0 else "None"
    duration_min = df_ep["start_min"].max()

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Clips", f"{len(df_ep)}")
    c2.metric("Episode Length", f"{duration_min:.1f} min")
    c3.metric("Inference Time (CPU)", f"{elapsed:.1f} s")
    c4.metric("Top Non-Neutral Emotion", top_non_neutral.capitalize())

    classes = bundle["classes"]

    # --- Visualization 1: 5-Minute Binned Emotion Trend Graph ---
    st.subheader("1. Emotion Trends Over Time (5-Minute Bins)")
    bin_counts = (
        df_ep.groupby(["bin_5m", "predicted_emotion"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=classes, fill_value=0)
    )
    bin_shares = bin_counts.div(bin_counts.sum(axis=1), axis=0)

    fig1, ax1 = plt.subplots(figsize=(11, 4.2), dpi=130)
    for emo in classes:
        if bin_shares[emo].sum() > 0:
            ax1.plot(
                bin_shares.index,
                bin_shares[emo],
                marker="o",
                linewidth=2,
                color=EMO_COLORS.get(emo, "#333333"),
                label=emo,
            )
    ax1.set_title("Share of Each Predicted Emotion per 5-Minute Bin")
    ax1.set_xlabel("Episode Time (5-Minute Bin Start, min)")
    ax1.set_ylabel("Emotion Share")
    ax1.set_ylim(-0.02, 1.02)
    ax1.grid(alpha=0.25)
    ax1.legend(loc="upper right", ncol=4, fontsize=9)
    st.pyplot(fig1)

    # --- Visualization 2: Per-Clip Emotion Timeline ---
    st.subheader("2. Per-Clip Emotion Timeline")
    fig2, ax2 = plt.subplots(figsize=(11, 3.6), dpi=130)
    y_map = {emo: i for i, emo in enumerate(classes)}
    y_vals = [y_map[e] for e in df_ep["predicted_emotion"]]
    colors = [EMO_COLORS.get(e, "#333333") for e in df_ep["predicted_emotion"]]

    ax2.scatter(df_ep["start_min"], y_vals, c=colors, s=45, alpha=0.85, edgecolors="black", linewidths=0.3)
    ax2.set_yticks(range(len(classes)))
    ax2.set_yticklabels(classes)
    ax2.set_xlabel("Clip Start Time (minutes)")
    ax2.set_ylabel("Predicted Emotion")
    ax2.set_title("Chronological Per-Clip Emotion Predictions")
    ax2.grid(axis="x", alpha=0.25)
    st.pyplot(fig2)

    # --- Output 3: Predictions Table & CSV Download ---
    st.subheader("3. Clip-Level Predictions Table")
    display_cols = [c for c in ["segment_id", "speaker", "start_s", "start_min", "predicted_emotion", "confidence", "transcript"] if c in df_ep.columns]
    st.dataframe(df_ep[display_cols], use_container_width=True, height=340)

    csv_bytes = df_ep.to_csv(index=False).encode("utf-8-sig")
    st.download_button(
        label="Download Predicted Emotions CSV",
        data=csv_bytes,
        file_name="predicted_podcast_emotions.csv",
        mime="text/csv",
    )
else:
    st.info("Upload a podcast episode CSV (`start_s`, `transcript`) above to generate predictions and trend plots.")