import streamlit as st
import pandas as pd
import torch
import plotly.express as px

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)

from scipy.special import softmax

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="AI Sentiment & Emotion Dashboard",
    page_icon="🤖",
    layout="wide"
)

# =====================================================
# MODEL NAMES
# =====================================================

SENTIMENT_MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
EMOTION_MODEL = "SamLowe/roberta-base-go_emotions"

# =====================================================
# LOAD MODELS
# =====================================================

@st.cache_resource(show_spinner=True)
def load_models():

    sentiment_tokenizer = AutoTokenizer.from_pretrained(
        SENTIMENT_MODEL
    )

    sentiment_model = AutoModelForSequenceClassification.from_pretrained(
        SENTIMENT_MODEL
    )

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

# =====================================================
# EMOTION EMOJIS
# =====================================================

emotion_emoji = {

    "admiration":"👏",
    "amusement":"😂",
    "anger":"😠",
    "annoyance":"😤",
    "approval":"👍",
    "caring":"🤗",
    "confusion":"😕",
    "curiosity":"🤔",
    "desire":"😍",
    "disappointment":"😞",
    "disapproval":"👎",
    "disgust":"🤢",
    "embarrassment":"😳",
    "excitement":"🤩",
    "fear":"😨",
    "gratitude":"🙏",
    "grief":"😭",
    "joy":"😊",
    "love":"❤️",
    "nervousness":"😰",
    "optimism":"🌟",
    "pride":"😎",
    "realization":"💡",
    "relief":"😌",
    "remorse":"😔",
    "sadness":"😢",
    "surprise":"😲",
    "neutral":"😐"

}

# =====================================================
# SIDEBAR
# =====================================================

with st.sidebar:

    st.title("📘 About")

    st.markdown("""
### AI Sentiment & Emotion Dashboard

This application combines two Transformer models.

### 😊 Sentiment Analysis

**Model**
- CardiffNLP Twitter RoBERTa

Outputs

- 😊 Positive
- 😐 Neutral
- 😡 Negative

---

### ❤️ Emotion Detection

**Model**
- GoEmotions RoBERTa

Detects 28 emotions including:

- Joy
- Love
- Anger
- Sadness
- Fear
- Surprise
- Gratitude
- Curiosity
- Optimism
- Relief
- Pride
- Excitement
- and many more...
""")

# =====================================================
# APP TITLE
# =====================================================

st.title("🤖 AI Sentiment & Emotion Analysis Dashboard")

st.write(
    """
Analyze text using two powerful Transformer models.

- **CardiffNLP RoBERTa** for Sentiment Analysis
- **GoEmotions RoBERTa** for Emotion Detection
"""
)

st.markdown("---")
# =====================================================
# SENTIMENT ANALYSIS FUNCTION
# =====================================================

def analyze_sentiment(text):

    text = str(text).strip()

    if text == "":
        return (
            0.0,
            1.0,
            0.0,
            "Neutral"
        )

    encoded = sentiment_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        output = sentiment_model(**encoded)

    scores = softmax(
        output.logits.detach().cpu().numpy()[0]
    )

    negative = float(scores[0])
    neutral = float(scores[1])
    positive = float(scores[2])

    sentiment_index = scores.argmax()

    sentiment_labels = [
        "Negative",
        "Neutral",
        "Positive"
    ]

    sentiment = sentiment_labels[sentiment_index]

    return (
        negative,
        neutral,
        positive,
        sentiment
    )


# =====================================================
# EMOTION ANALYSIS FUNCTION
# =====================================================

def analyze_emotion(text):

    text = str(text).strip()

    if text == "":
        labels = list(
            emotion_model.config.id2label.values()
        )

        scores = [0.0] * len(labels)

        return (
            "neutral",
            "😐",
            1.0,
            scores,
            labels
        )

    encoded = emotion_tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )

    with torch.no_grad():
        output = emotion_model(**encoded)

    scores = softmax(
        output.logits.detach().cpu().numpy()[0]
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
# =====================================================
# SINGLE TEXT ANALYSIS
# =====================================================

st.header("Analyze Single Text")

text = st.text_area(
    "Enter text",
    height=180,
    placeholder="Type a customer review, tweet, message, or comment..."
)

if st.button("🚀 Analyze Text", use_container_width=True):

    if text.strip() == "":

        st.warning("Please enter some text.")

    else:

        with st.spinner("Analyzing..."):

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

        # ============================================
        # SENTIMENT METRICS
        # ============================================

        st.subheader("📊 Sentiment Scores")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "😡 Negative",
            f"{negative:.2%}"
        )

        c2.metric(
            "😐 Neutral",
            f"{neutral:.2%}"
        )

        c3.metric(
            "😊 Positive",
            f"{positive:.2%}"
        )

        # ============================================
        # OVERALL SENTIMENT
        # ============================================

        st.subheader("Overall Sentiment")

        if sentiment == "Positive":

            st.success("😊 Positive")

        elif sentiment == "Negative":

            st.error("😡 Negative")

        else:

            st.info("😐 Neutral")

        # ============================================
        # DETECTED EMOTION
        # ============================================

        st.subheader("Detected Emotion")

        st.success(
            f"{emoji} {emotion.title()}"
        )

        st.metric(
            "Emotion Confidence",
            f"{confidence:.2%}"
        )

        # ============================================
        # SENTIMENT BAR CHART
        # ============================================

        sentiment_df = pd.DataFrame({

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
            sentiment_df.set_index("Sentiment")
        )

        # ============================================
        # TOP 10 EMOTIONS
        # ============================================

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

        # ============================================
        # ALL EMOTION SCORES
        # ============================================

        with st.expander("View All Emotion Scores"):

            display_df = emotion_df.copy()

            display_df["Confidence (%)"] = (
                display_df["Score"] * 100
            ).round(2)

            display_df = display_df.drop(
                columns="Score"
            )

            st.dataframe(
                display_df,
                use_container_width=True
            )

st.markdown("---")
# =====================================================
# CSV / EXCEL FILE ANALYSIS
# =====================================================

st.header("📂 CSV / Excel Sentiment Analysis")

uploaded_file = st.file_uploader(
    "Upload a CSV or Excel file",
    type=["csv", "xlsx"]
)

if uploaded_file is not None:

    try:

        # ============================================
        # READ FILE
        # ============================================

        if uploaded_file.name.lower().endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)

        df = df.dropna(how="all")
        df = df.reset_index(drop=True)

        st.success("✅ File loaded successfully")

        c1, c2 = st.columns(2)

        c1.metric("Rows", len(df))
        c2.metric("Columns", len(df.columns))

        st.subheader("Preview")

        st.dataframe(
            df.head(),
            use_container_width=True
        )

        # ============================================
        # SELECT TEXT COLUMN
        # ============================================

        text_column = st.selectbox(
            "Select the column containing customer reviews",
            df.columns
        )

        if df[text_column].isna().all():

            st.error(
                "The selected column contains only empty values."
            )

            st.stop()

        df[text_column] = (
            df[text_column]
            .fillna("")
            .astype(str)
        )

        # ============================================
        # ANALYZE BUTTON
        # ============================================

        if st.button(
            "🚀 Analyze File",
            use_container_width=True
        ):

            progress_bar = st.progress(0)

            status = st.empty()

            total_rows = len(df)

            results = []

            status.info(
                f"Analyzing {total_rows} reviews..."
            )

            # ============================================
            # LOOP THROUGH REVIEWS
            # ============================================

            for index, review in enumerate(df[text_column]):

                review = review.strip()

                try:

                    # -----------------------------
                    # EMPTY REVIEW
                    # -----------------------------

                    if review == "":

                        results.append({

                            "Review": "",

                            "Sentiment": "Neutral",

                            "Negative (%)": 0,

                            "Neutral (%)": 100,

                            "Positive (%)": 0,

                            "Emotion": "neutral",

                            "Emotion Emoji": "😐",

                            "Emotion Confidence (%)": 100

                        })

                    else:

                        (
                            negative,
                            neutral,
                            positive,
                            sentiment
                        ) = analyze_sentiment(review)

                        (
                            emotion,
                            emoji,
                            confidence,
                            emotion_scores,
                            emotion_labels
                        ) = analyze_emotion(review)

                        emotion_dict = {

                            emotion_labels[i]:
                            round(
                                float(emotion_scores[i]) * 100,
                                2
                            )

                            for i in range(
                                len(emotion_labels)
                            )

                        }

                        results.append({

                            "Review": review,

                            "Sentiment": sentiment,

                            "Negative (%)":
                                round(negative * 100, 2),

                            "Neutral (%)":
                                round(neutral * 100, 2),

                            "Positive (%)":
                                round(positive * 100, 2),

                            "Emotion": emotion,

                            "Emotion Emoji": emoji,

                            "Emotion Confidence (%)":
                                round(confidence * 100, 2),

                            **emotion_dict

                        })

                except Exception as e:

                    results.append({

                        "Review": review,

                        "Sentiment": "Error",

                        "Negative (%)": 0,

                        "Neutral (%)": 0,

                        "Positive (%)": 0,

                        "Emotion": "",

                        "Emotion Emoji": "",

                        "Emotion Confidence (%)": 0

                    })

                progress_bar.progress(
                    (index + 1) / total_rows
                )

                status.info(
                    f"Processed {index + 1} of {total_rows} reviews"
                )

            # ============================================
            # CREATE FINAL DATAFRAME
            # ============================================

            result_df = pd.DataFrame(results)

            final_df = pd.concat(

                [

                    df.reset_index(drop=True),

                    result_df.reset_index(drop=True)

                ],

                axis=1

            )

            progress_bar.empty()

            status.success(
                "✅ Analysis completed successfully!"
            )

            st.subheader("📋 Analysis Results")

            st.dataframe(
                final_df,
                use_container_width=True
            )
            # =====================================================
            # SENTIMENT SUMMARY
            # =====================================================

            st.markdown("---")
            st.header("📊 Sentiment Analysis Summary")

            sentiment_count = (
                final_df["Sentiment"]
                .value_counts()
                .reindex(
                    ["Positive", "Neutral", "Negative"],
                    fill_value=0
                )
            )

            total_reviews = sentiment_count.sum()

            sentiment_summary = pd.DataFrame({

                "Sentiment": sentiment_count.index,

                "Count": sentiment_count.values,

                "Percentage": (
                    sentiment_count.values
                    / total_reviews
                    * 100
                ).round(2)

            })

            # =====================================================
            # METRICS
            # =====================================================

            c1, c2, c3 = st.columns(3)

            c1.metric(
                "😊 Positive",
                f"{sentiment_summary.loc[0,'Percentage']:.2f}%"
            )

            c2.metric(
                "😐 Neutral",
                f"{sentiment_summary.loc[1,'Percentage']:.2f}%"
            )

            c3.metric(
                "😡 Negative",
                f"{sentiment_summary.loc[2,'Percentage']:.2f}%"
            )

            # =====================================================
            # SUMMARY TABLE
            # =====================================================

            st.subheader("📋 Sentiment Distribution")

            st.dataframe(
                sentiment_summary,
                use_container_width=True
            )

            # =====================================================
            # DONUT CHART
            # =====================================================

            st.subheader("🥧 Overall Sentiment Distribution")

            fig = px.pie(

                sentiment_summary,

                names="Sentiment",

                values="Count",

                hole=0.60,

                title="Customer Review Sentiment"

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

            # =====================================================
            # DOMINANT SENTIMENT
            # =====================================================

            dominant = sentiment_summary.sort_values(
                "Count",
                ascending=False
            ).iloc[0]

            if dominant["Sentiment"] == "Positive":

                st.success(
                    f"😊 Overall sentiment is **POSITIVE** ({dominant['Percentage']:.2f}%)."
                )

            elif dominant["Sentiment"] == "Negative":

                st.error(
                    f"😡 Overall sentiment is **NEGATIVE** ({dominant['Percentage']:.2f}%)."
                )

            else:

                st.info(
                    f"😐 Overall sentiment is **NEUTRAL** ({dominant['Percentage']:.2f}%)."
                )

            # =====================================================
            # TOP 10 EMOTIONS
            # =====================================================

            st.markdown("---")
            st.subheader("😊 Top 10 Average Emotions")

            emotion_columns = [
                col
                for col in final_df.columns
                if col in emotion_model.config.id2label.values()
            ]

            if len(emotion_columns) > 0:

                emotion_summary = (

                    final_df[emotion_columns]

                    .mean()

                    .sort_values(ascending=False)

                    .head(10)

                    .reset_index()

                )

                emotion_summary.columns = [

                    "Emotion",
                    "Average Score (%)"

                ]

                st.bar_chart(
                    emotion_summary.set_index("Emotion")
                )

                st.dataframe(
                    emotion_summary,
                    use_container_width=True
                )

            # =====================================================
            # DOWNLOAD BUTTON
            # =====================================================

            st.markdown("---")

            st.subheader("📥 Download Results")

            csv = final_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(

                label="📥 Download Analyzed CSV",

                data=csv,

                file_name="sentiment_emotion_results.csv",

                mime="text/csv",

                use_container_width=True

            )

            st.success("🎉 Analysis completed successfully!")
    except Exception as e:
        st.error(
            f"❌ Error while processing file:\n\n{e}"
        )
# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.caption(
    "❤️ Powered by CardiffNLP RoBERTa Sentiment Analysis + SamLowe GoEmotions"
)
        
