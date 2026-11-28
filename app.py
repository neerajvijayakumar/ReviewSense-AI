
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt


from summarizer import (
    summarize_reviews,
    analyze_aspects,
    generate_overall_summary
)


# =====================================
# 1. PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="ReviewSense AI",
    page_icon="⭐",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================
# 2. CUSTOM CSS
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #0b1120;
    color: #e2e8f0;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
    max-width: 1400px;
}

h1 {
    color: #60a5fa !important;
    font-weight: 800 !important;
}

h2, h3 {
    color: #e2e8f0 !important;
}

p, label {
    color: #cbd5e1;
}

[data-testid="stMetric"] {
    background-color: #172338;
    border: 1px solid #263750;
    padding: 20px;
    border-radius: 14px;
}

[data-testid="stMetricLabel"] {
    color: #94a3b8 !important;
}

[data-testid="stMetricValue"] {
    color: #38bdf8 !important;
    font-weight: 800;
}

.stButton > button {
    background-color: #2563eb;
    color: white;
    border: none;
    border-radius: 9px;
    padding: 0.55rem 1rem;
    font-weight: 600;
    width: 100%;
}

.stButton > button:hover {
    background-color: #1d4ed8;
    color: white;
}

[data-testid="stDataFrame"] {
    border: 1px solid #334155;
    border-radius: 10px;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
    color: #cbd5e1;
}

.stTabs [aria-selected="true"] {
    color: #60a5fa !important;
}

div[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #263750;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# 3. LOAD TRAINED MODEL
# =====================================

@st.cache_resource
def load_model():
    return joblib.load("models/sentiment_model.pkl")


model = load_model()


# =====================================
# 4. HEADER
# =====================================

st.title("⭐ ReviewSense AI")

st.markdown(
    "### Intelligent Customer Review Analysis"
)

st.markdown(
    "Understand customer opinions, discover product "
    "strengths and weaknesses, and make better decisions "
    "using Machine Learning."
)

st.divider()


# =====================================
# 5. DISPLAY ANALYSIS FUNCTION
# =====================================

def display_analysis(reviews, predictions):

    results = pd.DataFrame({
        "Review": reviews,
        "Sentiment": predictions
    })

    positive_count = sum(
        p == "positive" for p in predictions
    )

    negative_count = sum(
        p == "negative" for p in predictions
    )

    total_count = len(reviews)

    positive_percentage = (
        positive_count / total_count * 100
    )

    negative_percentage = (
        negative_count / total_count * 100
    )

    # ---------------------------------
    # METRICS
    # ---------------------------------

    st.markdown("## 📊 Analysis Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Total Reviews",
        total_count
    )

    col2.metric(
        "Positive Reviews",
        positive_count,
        f"{positive_percentage:.1f}%"
    )

    col3.metric(
        "Negative Reviews",
        negative_count,
        f"{negative_percentage:.1f}%"
    )

    st.divider()

    # ---------------------------------
    # INDIVIDUAL REVIEW ANALYSIS
    # ---------------------------------

    st.markdown("## 📋 Individual Review Analysis")

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    # ---------------------------------
    # SENTIMENT DISTRIBUTION
    # ---------------------------------

    st.markdown("## 📈 Sentiment Distribution")

    chart_col1, chart_col2 = st.columns(2)

    sentiment_counts = results[
        "Sentiment"
    ].value_counts().reindex(
        ["positive", "negative"],
        fill_value=0
    )

    # ---------------------------------
    # GREEN AND RED BAR CHART
    # ---------------------------------

    with chart_col1:

        fig, ax = plt.subplots(figsize=(6, 4))

        fig.patch.set_facecolor("#172338")
        ax.set_facecolor("#172338")

        labels = ["Positive", "Negative"]

        values = [
            sentiment_counts["positive"],
            sentiment_counts["negative"]
        ]

        colors = ["#22c55e", "#ef4444"]

        bars = ax.bar(
            labels,
            values,
            color=colors,
            width=0.55
        )

        ax.set_xticks([0, 1])

        ax.set_xticklabels(
            labels,
            color="white",
            fontsize=11,
            fontweight="bold"
        )

        ax.bar_label(
            bars,
            padding=5,
            color="white",
            fontsize=11
        )

        ax.set_title(
            "Positive vs Negative Reviews",
            color="white",
            fontsize=13,
            fontweight="bold"
        )

        ax.set_ylabel(
            "Number of Reviews",
            color="white"
        )

        ax.tick_params(
            axis="y",
            colors="white"
        )

        ax.grid(
            axis="y",
            alpha=0.2
        )

        for spine in ax.spines.values():
            spine.set_color("#334155")

        st.pyplot(fig)
        plt.close(fig)

    # ---------------------------------
    # PIE CHART
    # ---------------------------------

    with chart_col2:

        fig, ax = plt.subplots(figsize=(5, 4))

        fig.patch.set_facecolor("#172338")
        ax.set_facecolor("#172338")

        ax.pie(
            [positive_count, negative_count],
            labels=["Positive", "Negative"],
            autopct="%1.1f%%",
            startangle=90,
            colors=["#22c55e", "#ef4444"],
            textprops={
                "color": "white",
                "fontsize": 10
            }
        )

        ax.set_title(
            "Customer Sentiment",
            color="white",
            fontsize=13,
            fontweight="bold"
        )

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # ---------------------------------
    # CUSTOMER FEEDBACK SUMMARY
    # ---------------------------------

    st.markdown("## 📝 Customer Feedback Summary")

    summary = summarize_reviews(
        reviews,
        predictions
    )

    col1, col2 = st.columns(2)

    with col1:

        st.markdown("### 😊 What Customers Like")

        if summary["positive"]:

            for review in summary["positive"]:
                st.success(review)

        else:
            st.info("No positive reviews found.")

    with col2:

        st.markdown("### 😞 What Customers Dislike")

        if summary["negative"]:

            for review in summary["negative"]:
                st.error(review)

        else:
            st.info("No negative reviews found.")

    st.divider()

    # ---------------------------------
    # PRODUCT ASPECT ANALYSIS
    # ---------------------------------

    st.markdown("## 🔍 Product Aspect Analysis")

    aspects = analyze_aspects(
        reviews,
        predictions
    )

    if aspects:

        aspect_df = pd.DataFrame.from_dict(
            aspects,
            orient="index"
        )

        aspect_df.index.name = "Product Aspect"

        st.dataframe(
            aspect_df,
            use_container_width=True
        )

        st.caption(
            "Aspect analysis uses keyword matching "
            "and predicted sentiment."
        )

    else:

        st.info(
            "No recognized product aspects found."
        )

    st.divider()

    # ---------------------------------
    # OVERALL CUSTOMER SUMMARY
    # ---------------------------------

    st.markdown("## 🤖 Overall Customer Summary")

    overall_summary = generate_overall_summary(
        reviews,
        predictions,
        aspects
    )

    st.info(overall_summary)

    # ---------------------------------
    # DOWNLOAD ANALYSIS
    # ---------------------------------

    st.markdown("## 📥 Download Results")

    csv_data = results.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Analysis as CSV",
        data=csv_data,
        file_name="reviewsense_analysis.csv",
        mime="text/csv"
    )


# =====================================
# 6. USER INPUT TABS
# =====================================

tab1, tab2 = st.tabs([
    "📝 Paste Reviews",
    "📂 Upload CSV / Excel"
])


# =====================================
# 7. TAB 1 - PASTE REVIEWS
# =====================================

with tab1:

    st.markdown("## Analyze Customer Reviews")

    st.write(
        "Enter multiple customer reviews below. "
        "Write one review per line."
    )

    review_input = st.text_area(
        "Customer Reviews",
        height=180,
        placeholder=(
            "Battery backup is excellent.\n"
            "Camera quality is poor.\n"
            "Display looks amazing.\n"
            "Phone performance is slow."
        )
    )

    if st.button(
        "🚀 Analyze Reviews",
        key="paste_button"
    ):

        reviews = [
            line.strip()
            for line in review_input.split("\n")
            if line.strip()
        ]

        if reviews:

            predictions = model.predict(reviews)

            st.success(
                "Review analysis completed successfully!"
            )

            display_analysis(
                reviews,
                predictions
            )

        else:

            st.warning(
                "Please enter at least one review."
            )


# =====================================
# 8. TAB 2 - UPLOAD CSV / EXCEL
# =====================================

with tab2:

    st.markdown("## Upload Customer Reviews")

    st.write(
        "Upload a CSV or Excel file containing "
        "a column named review_text."
    )

    uploaded_file = st.file_uploader(
        "Choose your dataset",
        type=["csv", "xlsx"]
    )

    if uploaded_file is not None:

        try:

            if uploaded_file.name.lower().endswith(".csv"):

                df = pd.read_csv(uploaded_file)

            else:

                df = pd.read_excel(uploaded_file)

            st.markdown("### 📄 Dataset Preview")

            st.dataframe(
                df.head(),
                use_container_width=True,
                hide_index=True
            )

            if "review_text" not in df.columns:

                st.error(
                    "Your file must contain a "
                    "'review_text' column."
                )

            elif st.button(
                "🚀 Analyze Dataset",
                key="upload_button"
            ):

                reviews = (
                    df["review_text"]
                    .fillna("")
                    .astype(str)
                    .str.strip()
                )

                valid_reviews = reviews.ne("")

                clean_reviews = reviews[
                    valid_reviews
                ].tolist()

                if clean_reviews:

                    predictions = model.predict(
                        clean_reviews
                    )

                    st.success(
                        "Dataset analyzed successfully!"
                    )

                    display_analysis(
                        clean_reviews,
                        predictions
                    )

                else:

                    st.warning(
                        "No valid reviews found in the dataset."
                    )

        except Exception as error:

            st.error(
                f"Unable to process file: {error}"
            )


# =====================================
# 9. FOOTER
# =====================================

st.divider()

st.markdown(
    """
    <div style="text-align:center; color:#64748b; padding:15px;">
        <b>ReviewSense AI</b><br>
        Intelligent Customer Review Analysis System<br>
        Built using Python, Machine Learning and Streamlit
    </div>
    """,
    unsafe_allow_html=True
)
