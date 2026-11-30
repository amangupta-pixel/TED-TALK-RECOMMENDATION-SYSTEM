
import streamlit as st
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from deep_translator import GoogleTranslator


# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎤",
    layout="wide"
)


# ==========================================
# 2. CUSTOM DESIGN
# ==========================================

st.markdown("""
<style>

.main-title {
    font-size: 38px;
    font-weight: bold;
    color: #E62B1E;
    text-align: center;
}

.sub-title {
    font-size: 18px;
    text-align: center;
    color: gray;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# 3. HEADER
# ==========================================

st.markdown(
    '<div class="main-title">🎤 TED Talks Recommender</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="sub-title">Discover Ideas Worth Spreading</div>',
    unsafe_allow_html=True
)

st.write(
    "Find interesting TED Talks based on your "
    "interests and preferences."
)

st.divider()


# ==========================================
# 4. LOAD DATASET
# ==========================================

@st.cache_data
def load_data():

    path = "data/processed/ted_talks_cleaned.csv"

    data = pd.read_csv(r"C:\Users\bhava\OneDrive\Desktop\TED TALKS RECOMMADATION\data\processed_output\ted_talks_cleaned.csv")

    return data


try:

    df = load_data()

except FileNotFoundError:

    st.error(
        "Dataset not found! Please check your CSV path."
    )

    st.stop()

except Exception as e:

    st.error(f"Dataset loading error: {e}")

    st.stop()


# ==========================================
# 5. FIND DATASET COLUMNS
# ==========================================

def find_column(possible_columns):

    for col in possible_columns:

        if col in df.columns:
            return col

    return None


title_col = find_column([
    "title",
    "talks_title"
])

description_col = find_column([
    "description",
    "details",
    "summary"
])

tags_col = find_column([
    "tags_text",
    "tags",
    "topics"
])

transcript_col = find_column([
    "transcript",
    "transcripts"
])


if title_col is None:

    st.error("Title column not found!")

    st.write("Available columns:", df.columns.tolist())

    st.stop()


# ==========================================
# 6. CLEAN DATA
# ==========================================

df = df.dropna(subset=[title_col]).copy()

df = df.reset_index(drop=True)

df[title_col] = df[title_col].astype(str)

for col in [
    description_col,
    tags_col,
    transcript_col
]:

    if col is not None:

        df[col] = df[col].fillna("").astype(str)


# ==========================================
# 7. AUTOMATIC ENGLISH TRANSLATION
# ==========================================

@st.cache_data(show_spinner=False)
def translate_to_english(text):

    if pd.isna(text) or not str(text).strip():

        return ""

    text = str(text)

    try:

        translator = GoogleTranslator(
            source="auto",
            target="en"
        )

        result = translator.translate(text)

        return result if result else text

    except Exception as e:

        print("Translation error:", e)

        return text


# ==========================================
# 8. TRANSLATE ALL SEARCH TITLES
# ==========================================

original_titles = df[title_col].tolist()

with st.spinner(
    "Translating TED Talk titles into English..."
):

    english_titles = [
        translate_to_english(title)
        for title in original_titles
    ]


# Map English title back to original dataset title
english_to_original = {}

for original, english in zip(
    original_titles,
    english_titles
):

    if english not in english_to_original:

        english_to_original[english] = original


# Sort English dropdown options
english_dropdown_options = sorted(
    english_to_original.keys(),
    key=str.lower
)


# ==========================================
# 9. PREPARE TEXT DATA
# ==========================================

text_columns = [
    col for col in [
        title_col,
        description_col,
        tags_col,
        transcript_col
    ]
    if col is not None
]

df["combined_text"] = (
    df[text_columns]
    .fillna("")
    .astype(str)
    .agg(" ".join, axis=1)
)


# ==========================================
# 10. TF-IDF MODEL
# ==========================================

@st.cache_resource
def create_recommendation_model(text_data):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000
    )

    tfidf_matrix = vectorizer.fit_transform(
        text_data
    )

    similarity_matrix = cosine_similarity(
        tfidf_matrix
    )

    return similarity_matrix


with st.spinner(
    "Loading TED Talks recommendation model..."
):

    similarity_matrix = create_recommendation_model(
        tuple(df["combined_text"].tolist())
    )


# ==========================================
# 11. RECOMMENDATION FUNCTION
# ==========================================

def recommend_talks(selected_talk, top_n=5):

    matches = df.index[
        df[title_col] == selected_talk
    ].tolist()

    if not matches:

        return pd.DataFrame()

    selected_index = matches[0]

    scores = list(
        enumerate(similarity_matrix[selected_index])
    )

    scores = sorted(
        scores,
        key=lambda x: x[1],
        reverse=True
    )

    recommendations = []

    for index, score in scores:

        if index == selected_index:
            continue

        talk = df.iloc[index]

        recommendations.append({

            "Title": talk[title_col],

            "Description": (
                talk[description_col]
                if description_col
                else ""
            ),

            "Tags": (
                talk[tags_col]
                if tags_col
                else ""
            ),

            "Similarity Score": round(
                float(score), 4
            )

        })

        if len(recommendations) >= top_n:

            break

    return pd.DataFrame(recommendations)


# ==========================================
# 12. SIDEBAR
# ==========================================

st.sidebar.title("⚙️ Settings")

method = st.sidebar.selectbox(

    "Choose Recommendation Model",

    [
        "Content-Based",
        "Collaborative Filtering",
        "Hybrid Recommendation"
    ]

)


# ==========================================
# 13. SEARCH TED TALKS IN ENGLISH
# ==========================================

st.subheader("🔍 Find Your TED Talk")

selected_english_title = st.selectbox(

    "Search or select a TED Talk in English",

    options=english_dropdown_options,

    placeholder="Type an English TED Talk title..."

)

# Convert English selection to original dataset title

selected_talk = english_to_original.get(
    selected_english_title
)


# ==========================================
# 14. USER INTERESTS
# ==========================================

st.subheader("❤️ Select Your Interests")

interest_options = [

    "Technology",
    "Artificial Intelligence",
    "Education",
    "Science",
    "Health",
    "Business",
    "Psychology",
    "Environment",
    "Innovation",
    "Leadership"

]

interests = st.multiselect(

    "Choose topics you are interested in",

    interest_options

)


# ==========================================
# 15. NUMBER OF RECOMMENDATIONS
# ==========================================

top_n = st.slider(

    "Number of Recommendations",

    min_value=1,

    max_value=10,

    value=5

)


# ==========================================
# 16. GENERATE RECOMMENDATIONS
# ==========================================

if st.button(
    "🚀 Generate Recommendations",
    type="primary"
):

    if not selected_talk:

        st.warning("Please select a TED Talk.")

    elif method == "Content-Based":

        recommendations = recommend_talks(
            selected_talk,
            top_n
        )

        if recommendations.empty:

            st.warning("No recommendations found.")

        else:

            st.success(
                "Recommendations generated successfully!"
            )

            st.subheader(
                "🌟 Recommended TED Talks in English"
            )

            for i, row in recommendations.iterrows():

                english_title = translate_to_english(
                    row["Title"]
                )

                english_description = translate_to_english(
                    row["Description"]
                )

                english_tags = translate_to_english(
                    row["Tags"]
                )

                with st.container(border=True):

                    st.markdown(
                        f"### {i + 1}. {english_title}"
                    )

                    st.write(
                        english_description
                    )

                    if english_tags:

                        st.caption(
                            f"Topics: {english_tags}"
                        )

                    st.metric(
                        "Similarity Score",
                        f"{row['Similarity Score']:.4f}"
                    )

    elif method == "Collaborative Filtering":

        st.info(
            "Collaborative Filtering model "
            "needs to be connected from Task 8."
        )

    elif method == "Hybrid Recommendation":

        st.info(
            "Hybrid Recommendation model "
            "needs to be connected from Task 10."
        )

    if interests:

        st.write(
            "**Your selected interests:**",
            ", ".join(interests)
        )


# ==========================================
# 17. FOOTER
# ==========================================

st.divider()

st.markdown(
    """
    <center>
        <h4>TED Talks Recommendation System</h4>
        <p>Powered by Machine Learning and NLP</p>
        <p>Developed using Python and Streamlit</p>
    </center>
    """,
    unsafe_allow_html=True
)
