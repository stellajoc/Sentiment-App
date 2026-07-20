import streamlit as st
import pandas as pd
import torch
import plotly.express as px

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from scipy.special import softmax

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="AI Sentiment & Emotion Analysis Dashboard",
    page_icon="😊",
    layout="wide"
)

# ----------------------------------
# MODEL NAMES
# ----------------------------------
SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"

# ----------------------------------
# LOAD MODELS
# ----------------------------------
@st.cache_resource
def load_models():

    # Sentiment Model
    sentiment_tokenizer = AutoTokenizer.from_pretrained(
        SENTIMENT_MODEL
    )

    sentiment_model = AutoModelForSequenceClassification.from_pretrained(
        SENTIMENT_MODEL
    )

    # Emotion Model
    emotion_tokenizer = AutoTokenizer.from_pretrained(
        EMOTION_MODEL
    )

    emotion_model = AutoModelForSequenceClassification.from_pretrained(
        EMOTION_MODEL
    )

    return (
        sentiment_tokenizer,
        sentiment_model,
        emotion_tokenizer,
        emotion_model
    )


(
    sentiment_tokenizer,
    sentiment_model,
    emotion_tokenizer,
    emotion_model
) = load_models()

# ----------------------------------
# EMOTION EMOJIS
# ----------------------------------
emotion_emoji = {
    "admiration": "👏",
    "amusement": "😂",
    "anger": "😠",
    "annoyance": "😤",
    "approval": "👍",
    "caring": "🤗",
    "confusion": "😕",
    "curiosity": "🤔",
    "desire": "😍",
    "disappointment": "😞",
    "disapproval": "👎",
    "disgust": "🤢",
    "embarrassment": "😳",
    "excitement": "🤩",
    "fear": "😨",
    "gratitude": "🙏",
    "grief": "😭",
    "joy": "😊",
    "love": "❤️",
    "nervousness": "😰",
    "optimism": "🌟",
    "pride": "😎",
    "realization": "💡",
    "relief": "😌",
    "remorse": "😔",
    "sadness": "😢",
    "surprise": "😲",
    "neutral": "😐"
}

# ----------------------------------
# SIDEBAR
# ----------------------------------
with st.sidebar:

    st.title("📘 About")

    st.info(
        """
### AI Sentiment & Emotion Dashboard

This application combines two transformer models.

### 😊 Sentiment Model
CardiffNLP Twitter RoBERTa

Outputs:

- Positive
- Neutral
- Negative

---

### 😊 Emotion Model

GoEmotions RoBERTa

Detects 28 human emotions such as:

- Joy
- Love
- Anger
- Sadness
- Fear
- Gratitude
- Surprise
- Optimism
- Curiosity
- and many more.
"""
    )
    # ----------------------------------
# SENTIMENT ANALYSIS FUNCTION
# ----------------------------------
def analyze_sentiment(text):

    encoded = sentiment_tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        output = sentiment_model(**encoded)

    scores = softmax(
        output.logits.detach().numpy()[0]
    )

    negative = float(scores[0])
    neutral = float(scores[1])
    positive = float(scores[2])

    if positive >= neutral and positive >= negative:
        sentiment = "Positive"

    elif negative >= positive and negative >= neutral:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return (
        negative,
        neutral,
        positive,
        sentiment
    )


# ----------------------------------
# EMOTION ANALYSIS FUNCTION
# ----------------------------------
def analyze_emotion(text):

    encoded = emotion_tokenizer(
        str(text),
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        output = emotion_model(**encoded)

    scores = softmax(
        output.logits.detach().numpy()[0]
    )

    labels = list(
        emotion_model.config.id2label.values()
    )

    best_index = scores.argmax()

    emotion = labels[best_index]

    emoji = emotion_emoji.get(
        emotion,
        "🙂"
    )

    confidence = float(
        scores[best_index]
    )

    return (
        emotion,
        emoji,
        confidence,
        scores,
        labels
    )


# ----------------------------------
# APP TITLE
# ----------------------------------
st.title("😊 AI Sentiment & Emotion Analysis Dashboard")

st.write(
    """
Analyze text using two AI models:

- **CardiffNLP Twitter RoBERTa** → Sentiment Analysis
- **GoEmotions RoBERTa** → Emotion Detection
"""
)
# ==================================
# SINGLE TEXT ANALYSIS
# ==================================
st.header("✍️ Analyze Single Text")

text = st.text_area(
    "Enter text below",
    height=180,
    placeholder="Type a review, tweet, message, or comment..."
)

if st.button("Analyze"):

    if not text.strip():

        st.warning("Please enter some text.")

    else:

        with st.spinner("Analyzing text..."):

            (
                negative,
                neutral,
                positive,
                sentiment
            ) = analyze_sentiment(text)

            (
                emotion,
                emoji,
                confidence,
                emotion_scores,
                emotion_labels
            ) = analyze_emotion(text)

        # ----------------------------
        # SENTIMENT SCORES
        # ----------------------------
        st.subheader("📊 Sentiment Scores")

        col1, col2, col3 = st.columns(3)

        with col1:
            st.metric(
                "Negative 😡",
                f"{negative:.2%}"
            )

        with col2:
            st.metric(
                "Neutral 😐",
                f"{neutral:.2%}"
            )

        with col3:
            st.metric(
                "Positive 😊",
                f"{positive:.2%}"
            )

        # ----------------------------
        # OVERALL SENTIMENT
        # ----------------------------
        st.subheader("Overall Sentiment")

        if sentiment == "Positive":
            st.success("😊 Positive")

        elif sentiment == "Negative":
            st.error("😡 Negative")

        else:
            st.info("😐 Neutral")

        # ----------------------------
        # DETECTED EMOTION
        # ----------------------------
        st.subheader("Detected Emotion")

        st.success(
            f"{emotion.title()} {emoji}"
        )

        st.metric(
            "Emotion Confidence",
            f"{confidence:.2%}"
        )

        # ----------------------------
        # SENTIMENT BAR CHART
        # ----------------------------
        sentiment_chart = pd.DataFrame({

            "Sentiment": [
                "Negative",
                "Neutral",
                "Positive"
            ],

            "Score": [
                negative,
                neutral,
                positive
            ]

        })

        st.subheader("📈 Sentiment Visualization")

        st.bar_chart(
            sentiment_chart.set_index("Sentiment")
        )

        # ----------------------------
        # EMOTION CHART
        # ----------------------------
        emotion_df = pd.DataFrame({

            "Emotion": emotion_labels,
            "Score": emotion_scores

        })

        emotion_df = emotion_df.sort_values(
            by="Score",
            ascending=False
        )

        top10 = emotion_df.head(10)

        st.subheader("😊 Top 10 Emotion Scores")

        st.bar_chart(
            top10.set_index("Emotion")
        )

        # ----------------------------
        # ALL EMOTION SCORES
        # ----------------------------
        with st.expander("View All Emotion Scores"):

            display_df = emotion_df.copy()

            display_df["Score"] = (
                display_df["Score"] * 100
            ).round(2)

            display_df.rename(
                columns={
                    "Score": "Confidence (%)"
                },
                inplace=True
            )

            st.dataframe(
                display_df,
                use_container_width=True
            )
                        # ----------------------------
            # ==================================
# FILE ANALYSIS
# ==================================
st.header("📂 Upload CSV or Excel File")

uploaded_file = st.file_uploader(
    "Choose a CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        # -----------------------------
        # READ FILE
        # -----------------------------
        if uploaded_file.name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        st.subheader("Preview")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        # -----------------------------
        # SELECT TEXT COLUMN
        # -----------------------------
        text_column = st.selectbox(
            "Select the text column",
            df.columns
        )

        # -----------------------------
        # ANALYZE FILE
        # -----------------------------
        if st.button("Analyze File"):

            results = []

            progress = st.progress(0)

            total = len(df)

            with st.spinner("Analyzing reviews..."):

                for i, value in enumerate(df[text_column]):

                    text = "" if pd.isna(value) else str(value)

                    (
                        negative,
                        neutral,
                        positive,
                        sentiment
                    ) = analyze_sentiment(text)

                    (
                        emotion,
                        emoji,
                        confidence,
                        emotion_scores,
                        emotion_labels
                    ) = analyze_emotion(text)

                    emotion_probability = {

                        emotion_labels[j]:
                        round(float(emotion_scores[j]) * 100, 2)

                        for j in range(len(emotion_labels))

                    }

                    results.append({

                        "Review": text,

                        "Negative (%)": round(negative * 100, 2),

                        "Neutral (%)": round(neutral * 100, 2),

                        "Positive (%)": round(positive * 100, 2),

                        "Sentiment": sentiment,

                        "Emotion": emotion,

                        "Emotion Emoji": emoji,

                        "Emotion Confidence (%)":
                            round(confidence * 100, 2),

                        **emotion_probability

                    })

                    progress.progress((i + 1) / total)

            result_df = pd.DataFrame(results)

            final_df = pd.concat(
                [df.reset_index(drop=True), result_df],
                axis=1
            )

            st.success("✅ Analysis Complete!")

            st.subheader("Analyzed Dataset")

            st.dataframe(
                final_df,
                use_container_width=True
            )

            # ==========================================
            # SENTIMENT SUMMARY
            # ==========================================
            st.subheader("🥧 Overall Sentiment Distribution")

            sentiment_summary = (
                final_df["Sentiment"]
                .value_counts()
                .rename_axis("Sentiment")
                .reset_index(name="Count")
            )

            sentiment_summary["Percentage"] = (
                sentiment_summary["Count"]
                / sentiment_summary["Count"].sum()
                * 100
            ).round(2)

            # Three metrics
            positive_pct = sentiment_summary.loc[
                sentiment_summary["Sentiment"] == "Positive",
                "Percentage"
            ].sum()

            neutral_pct = sentiment_summary.loc[
                sentiment_summary["Sentiment"] == "Neutral",
                "Percentage"
            ].sum()

            negative_pct = sentiment_summary.loc[
                sentiment_summary["Sentiment"] == "Negative",
                "Percentage"
            ].sum()

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "😊 Positive",
                f"{positive_pct:.2f}%"
            )

            col2.metric(
                "😐 Neutral",
                f"{neutral_pct:.2f}%"
            )

            col3.metric(
                "😡 Negative",
                f"{negative_pct:.2f}%"
            )

            # Table
            st.subheader("Sentiment Summary")

            st.dataframe(
                sentiment_summary,
                use_container_width=True
            )

            # Donut Chart
            fig = px.pie(
                sentiment_summary,
                names="Sentiment",
                values="Count",
                hole=0.50,
                title="Overall Sentiment Distribution"
            )

            fig.update_traces(
                textposition="inside",
                textinfo="label+percent"
            )

            fig.update_layout(
                title_x=0.5
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )
                        # ==========================================
            # TOP 10 DETECTED EMOTIONS
            # ==========================================
            st.subheader("😊 Top 10 Detected Emotions")

            emotion_columns = emotion_labels

            emotion_average = (
                final_df[emotion_columns]
                .mean()
                .sort_values(ascending=False)
                .head(10)
            )

            emotion_summary = emotion_average.reset_index()

            emotion_summary.columns = [
                "Emotion",
                "Average Confidence (%)"
            ]

            st.bar_chart(
                emotion_summary.set_index("Emotion")
            )

            st.dataframe(
                emotion_summary,
                use_container_width=True
            )

            # ==========================================
            # MOST COMMON EMOTION
            # ==========================================
            top_emotion = emotion_summary.iloc[0]["Emotion"]
            top_score = emotion_summary.iloc[0]["Average Confidence (%)"]

            st.success(
                f"🏆 Most Common Emotion: "
                f"**{top_emotion.title()}** ({top_score:.2f}%)"
            )

            # ==========================================
            # DOWNLOAD RESULTS
            # ==========================================
            csv = final_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="📥 Download Results CSV",
                data=csv,
                file_name="sentiment_emotion_results.csv",
                mime="text/csv"
            )

    except Exception as e:

        st.error(
            f"❌ Error: {e}"
        )


# ==========================================
# FOOTER
# ==========================================
st.markdown("---")

st.caption(
    "Powered by ❤️ CardiffNLP Twitter RoBERTa Sentiment Model "
    "and SamLowe GoEmotions RoBERTa"
)