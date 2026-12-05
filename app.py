import streamlit as st
import pandas as pd
import numpy as np

from deep_translator import GoogleTranslator
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="TED Talks Recommender",
    page_icon="🎤",
    layout="wide"
)

st.title("🎤 TED Talks Recommendation System")

st.markdown("""
### Discover ideas worth spreading!

Get personalized TED Talk recommendations using:
- Content-Based Filtering
- Collaborative Filtering
- Hybrid Recommendation
""")

# =====================================================
# 2. FILE PATHS
# =====================================================

TED_PATH = (
    r"C:\Users\bhava\OneDrive\Desktop"
    r"\TED TALKS RECOMMADATION\data\processed_output"
    r"\ted_talks_cleaned.csv"
)

INTERACTION_PATH = (
    r"C:\Users\bhava\OneDrive\Desktop"
    r"\TED TALKS RECOMMADATION\data\interaction"
    r"\user_interactions.csv"
)

# =====================================================
# 3. LOAD TED DATASET
# =====================================================

@st.cache_data
def load_data():

    data = pd.read_csv(TED_PATH)

    return data


try:
    df = load_data()

except FileNotFoundError:
    st.error("TED Talks dataset not found. Check the file path.")
    st.stop()

if df.empty:
    st.error("TED Talks dataset is empty.")
    st.stop()


# =====================================================
# 4. LOAD INTERACTION DATASET
# =====================================================

@st.cache_data
def load_interactions():

    try:
        data = pd.read_csv(INTERACTION_PATH)
        return data

    except FileNotFoundError:
        return pd.DataFrame()


interactions = load_interactions()


# =====================================================
# 5. FIND DATASET COLUMNS
# =====================================================

def find_column(data, possible_names):

    column_map = {
        str(col).strip().lower(): col
        for col in data.columns
    }

    for name in possible_names:

        if name.lower() in column_map:
            return column_map[name.lower()]

    return None


title_col = find_column(
    df,
    ["title", "talks_title", "talk_title"]
)

description_col = find_column(
    df,
    ["description", "details", "summary"]
)

tags_col = find_column(
    df,
    ["tags_text", "tags", "topics"]
)

transcript_col = find_column(
    df,
    ["transcript", "transcripts"]
)

dataset_id_col = find_column(
    df,
    ["ted_talk_id", "talk_id", "id"]
)

if title_col is None:

    st.error("Title column not found in TED dataset.")

    st.write("Available columns:", df.columns.tolist())

    st.stop()


# =====================================================
# 6. PREPARE TED DATASET
# =====================================================

df = df.dropna(subset=[title_col]).copy()

df[title_col] = df[title_col].astype(str).str.strip()

df = df[
    df[title_col] != ""
].reset_index(drop=True)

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


# =====================================================
# 7. CONTENT-BASED MODEL
# =====================================================

@st.cache_resource
def create_content_model(text_data):

    vectorizer = TfidfVectorizer(
        stop_words="english",
        max_features=10000,
        ngram_range=(1, 2)
    )

    tfidf_matrix = vectorizer.fit_transform(
        list(text_data)
    )

    similarity_matrix = cosine_similarity(
        tfidf_matrix
    )

    return vectorizer, similarity_matrix


vectorizer, similarity_matrix = create_content_model(
    tuple(df["combined_text"].tolist())
)


# =====================================================
# 8. CONTENT-BASED RECOMMENDATION
# =====================================================

def recommend_talks(selected_talk, top_n=5):

    matches = df.index[
        df[title_col].str.casefold()
        == str(selected_talk).strip().casefold()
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

    results = []

    for index, score in scores:

        if index == selected_index:
            continue

        description = (
            df.iloc[index][description_col]
            if description_col
            else "Description not available"
        )

        results.append({
            "Title": df.iloc[index][title_col],
            "Description": description,
            "Similarity Score": round(float(score), 4)
        })

        if len(results) >= top_n:
            break

    return pd.DataFrame(results)


# =====================================================
# 9. PREPARE COLLABORATIVE FILTERING DATA
# =====================================================

@st.cache_data
def prepare_interaction_data(interaction_data, ted_data):

    if interaction_data.empty:
        return pd.DataFrame(), pd.DataFrame(), set(), None

    data = interaction_data.copy()

    # Find interaction columns

    user_col = find_column(
        data,
        ["user_id", "User ID"]
    )

    talk_col = find_column(
        data,
        ["ted_talk_id", "talk_id", "TED Talk ID"]
    )

    interaction_title_col = find_column(
        data,
        ["title", "talk_title", "ted_talk_title",
         "talks_title"]
    )

    rating_col = find_column(
        data,
        ["rating", "ratings"]
    )

    like_col = find_column(
        data,
        ["likes", "like", "liked", "like_status"]
    )

    dislike_col = find_column(
        data,
        ["dislikes", "dislike"]
    )

    watch_col = find_column(
        data,
        ["watch_history", "watched", "watch status"]
    )

    saved_col = find_column(
        data,
        ["saved", "bookmarks", "bookmark"]
    )

    if user_col is None:
        return pd.DataFrame(), pd.DataFrame(), set(), None

    if talk_col is None and interaction_title_col is None:
        return pd.DataFrame(), pd.DataFrame(), set(), None

    # Match interaction records to TED Talk rows.

    title_map = {
        str(title).strip().casefold(): idx
        for idx, title in enumerate(ted_data[title_col])
    }

    data["matched_index"] = np.nan

    if interaction_title_col is not None:

        data["matched_index"] = (
            data[interaction_title_col]
            .astype(str)
            .str.strip()
            .str.casefold()
            .map(title_map)
        )

    elif talk_col is not None and dataset_id_col is not None:

        id_map = {
            str(value).strip(): idx
            for idx, value in enumerate(
                ted_data[dataset_id_col]
            )
            if pd.notna(value)
        }

        data["matched_index"] = (
            data[talk_col]
            .astype(str)
            .str.strip()
            .map(id_map)
        )

    if data["matched_index"].isna().all():

        return pd.DataFrame(), pd.DataFrame(), set(), user_col

    data = data.dropna(
        subset=["matched_index"]
    ).copy()

    data["matched_index"] = (
        data["matched_index"].astype(int)
    )

    # Build interaction scores.

    data["score"] = 0.0

    if rating_col is not None:

        data["score"] += pd.to_numeric(
            data[rating_col],
            errors="coerce"
        ).fillna(0)

    def is_positive(value):

        return str(value).strip().lower() in [
            "like", "liked", "yes", "true", "1"
        ]

    def is_negative(value):

        return str(value).strip().lower() in [
            "dislike", "disliked", "no", "false", "-1"
        ]

    if like_col is not None:

        data.loc[
            data[like_col].apply(is_positive),
            "score"
        ] += 1

    if dislike_col is not None:

        data.loc[
            data[dislike_col].apply(is_positive),
            "score"
        ] -= 1

    # Support a combined likes/dislikes column.

    if like_col is not None and str(like_col).lower() in [
        "like_status", "liked"
    ]:

        data.loc[
            data[like_col].apply(is_negative),
            "score"
        ] -= 1

    if watch_col is not None:

        data.loc[
            data[watch_col].apply(is_positive),
            "score"
        ] += 0.5

    if saved_col is not None:

        data.loc[
            data[saved_col].apply(is_positive),
            "score"
        ] += 0.5

    # Create user-item matrix.

    user_item = data.pivot_table(
        index=user_col,
        columns="matched_index",
        values="score",
        aggfunc="mean",
        fill_value=0
    )

    # Include every TED Talk, even those without interactions.

    user_item = user_item.reindex(
        columns=range(len(ted_data)),
        fill_value=0
    )

    # Keep track of previously interacted talks.

    seen_items = set(
        zip(
            data[user_col].astype(str),
            data["matched_index"].astype(int)
        )
    )

    if user_item.empty:
        return pd.DataFrame(), pd.DataFrame(), seen_items, user_col

    # Calculate user similarity.

    user_similarity = cosine_similarity(
        user_item.values
    )

    similarity_df = pd.DataFrame(
        user_similarity,
        index=user_item.index,
        columns=user_item.index
    )

    return user_item, similarity_df, seen_items, user_col


# =====================================================
# 10. COLLABORATIVE FILTERING RECOMMENDATION
# =====================================================

def collaborative_recommend(user_id, top_n=5):

    user_item, similarity_df, seen_items, user_col = (
        prepare_interaction_data(
            interactions,
            df
        )
    )

    if user_item.empty:

        return pd.DataFrame()

    actual_user = next(
        (
            user for user in user_item.index
            if str(user) == str(user_id)
        ),
        None
    )

    if actual_user is None:

        return pd.DataFrame()

    if len(user_item.index) < 2:

        return pd.DataFrame()

    similarities = similarity_df.loc[actual_user]

    neighbor_similarities = similarities.drop(
        actual_user
    )

    other_users = user_item.drop(
        index=actual_user
    )

    # Weighted prediction from similar users.

    weights = neighbor_similarities.values

    weighted_scores = (
        weights @ other_users.values
    )

    denominator = np.abs(weights).sum()

    if denominator == 0:

        return pd.DataFrame()

    predicted_scores = (
        weighted_scores / denominator
    )

    scores = pd.Series(
        predicted_scores,
        index=user_item.columns
    )

    # Remove previously interacted talks.

    scores = scores[
        [
            (str(actual_user), int(idx)) not in seen_items
            for idx in scores.index
        ]
    ]

    scores = scores.sort_values(
        ascending=False
    )

    results = []

    for index, score in scores.head(top_n).items():

        index = int(index)

        if index < 0 or index >= len(df):
            continue

        description = (
            df.iloc[index][description_col]
            if description_col
            else "Description not available"
        )

        results.append({
            "Title": df.iloc[index][title_col],
            "Description": description,
            "Score": round(float(score), 4)
        })

    return pd.DataFrame(results)


# =====================================================
# 11. HYBRID RECOMMENDATION
# =====================================================

def hybrid_recommend(
    selected_talk,
    user_id,
    top_n=5,
    content_weight=0.5
):

    # Get content similarity for all TED Talks.

    content_matches = df.index[
        df[title_col].str.casefold()
        == str(selected_talk).strip().casefold()
    ].tolist()

    if not content_matches:
        return pd.DataFrame()

    selected_index = content_matches[0]

    content_scores = pd.Series(
        similarity_matrix[selected_index],
        index=range(len(df))
    )

    # Remove selected talk.

    content_scores = content_scores.drop(
        selected_index
    )

    # Get collaborative predictions.

    user_item, similarity_df, seen_items, user_col = (
        prepare_interaction_data(
            interactions,
            df
        )
    )

    if user_item.empty:
        return pd.DataFrame()

    actual_user = next(
        (
            user for user in user_item.index
            if str(user) == str(user_id)
        ),
        None
    )

    if actual_user is None or len(user_item.index) < 2:
        return pd.DataFrame()

    weights = similarity_df.loc[
        actual_user
    ].drop(actual_user).values

    other_users = user_item.drop(
        index=actual_user
    )

    denominator = np.abs(weights).sum()

    if denominator == 0:
        return pd.DataFrame()

    predicted = (
        weights @ other_users.values
    ) / denominator

    collaborative_scores = pd.Series(
        predicted,
        index=user_item.columns
    )

    # Remove talks already interacted with.

    collaborative_scores = collaborative_scores[
        [
            (str(actual_user), int(idx)) not in seen_items
            for idx in collaborative_scores.index
        ]
    ]

    # Normalize content scores.

    content_max = content_scores.max()

    if content_max > 0:
        content_scores = content_scores / content_max

    # Normalize collaborative scores.

    if not collaborative_scores.empty:

        minimum = collaborative_scores.min()
        maximum = collaborative_scores.max()

        if maximum > minimum:

            collaborative_scores = (
                collaborative_scores - minimum
            ) / (maximum - minimum)

        else:

            collaborative_scores[:] = 0

    # Combine both models for every TED Talk.

    results = []

    for index in range(len(df)):

        if index == selected_index:
            continue

        if (str(actual_user), index) in seen_items:
            continue

        content_score = float(
            content_scores.get(index, 0)
        )

        collaborative_score = float(
            collaborative_scores.get(index, 0)
        )

        hybrid_score = (
            content_weight * content_score
            +
            (1 - content_weight) * collaborative_score
        )

        description = (
            df.iloc[index][description_col]
            if description_col
            else "Description not available"
        )

        results.append({
            "Title": df.iloc[index][title_col],
            "Description": description,
            "Content Score": round(content_score, 4),
            "Collaborative Score": round(
                collaborative_score, 4
            ),
            "Hybrid Score": round(hybrid_score, 4)
        })

    result_df = pd.DataFrame(results)

    if result_df.empty:
        return result_df

    return result_df.sort_values(
        "Hybrid Score",
        ascending=False
    ).head(top_n).reset_index(drop=True)


# =====================================================
# 12. SIDEBAR SETTINGS
# =====================================================

st.sidebar.title("Recommendation Settings")

method = st.sidebar.selectbox(
    "Choose Recommendation Model",
    [
        "Content-Based",
        "Collaborative Filtering",
        "Hybrid Recommendation"
    ]
)

content_weight = 0.5

if method == "Hybrid Recommendation":

    content_weight = st.sidebar.slider(
        "Content-Based Weight",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.1
    )

    st.sidebar.write(
        f"Collaborative Weight: {1-content_weight:.1f}"
    )


# =====================================================
# 13. TALK SELECTION
# =====================================================

st.subheader("Select Your TED Talk")

talk_titles = sorted(
    df[title_col].dropna().astype(str).unique()
)

selected_talk = st.selectbox(
    "Search or select a TED Talk",
    talk_titles
)

top_n = st.slider(
    "Number of recommendations",
    min_value=1,
    max_value=10,
    value=5
)


# =====================================================
# 14. USER SELECTION
# =====================================================

selected_user = None

if method in [
    "Collaborative Filtering",
    "Hybrid Recommendation"
]:

    st.subheader("Select Your User")

    if interactions.empty:

        st.error(
            "Interaction dataset not found. "
            "Check data/interaction/user_interactions.csv"
        )

    else:

        user_col = find_column(
            interactions,
            ["user_id", "User ID"]
        )

        if user_col is None:

            st.error(
                "User ID column not found. "
                "Available columns: "
                + str(interactions.columns.tolist())
            )

        else:

            users = sorted(
                interactions[user_col]
                .dropna()
                .astype(str)
                .unique()
            )

            if users:

                selected_user = st.selectbox(
                    "Choose User ID",
                    users
                )

            else:

                st.warning("No users found in interaction data.")


# =====================================================
# 15. INTEREST SELECTION
# =====================================================

st.subheader("Choose Your Interests")

interest_options = [
    "Technology",
    "Artificial Intelligence",
    "Education",
    "Science",
    "Health",
    "Business",
    "Psychology",
    "Environment"
]

interests = st.multiselect(
    "Select your interests",
    interest_options
)


# =====================================================
# 16. TRANSLATE DISPLAY TEXT TO ENGLISH
# =====================================================

@st.cache_data(show_spinner=False)
def translate_to_english(value):

    if pd.isna(value) or not str(value).strip():
        return "Description not available"

    try:

        translator = GoogleTranslator(
            source="auto",
            target="en"
        )

        result = translator.translate(
            str(value)[:4500]
        )

        return result if result else str(value)

    except Exception:

        return str(value)


# =====================================================
# 17. GENERATE RECOMMENDATIONS
# =====================================================

if st.button(
    "Get Recommendations",
    type="primary"
):

    recommendations = pd.DataFrame()

    with st.spinner("Generating recommendations..."):

        if method == "Content-Based":

            recommendations = recommend_talks(
                selected_talk,
                top_n
            )

        elif method == "Collaborative Filtering":

            if selected_user is None:

                st.error("Please select a valid user.")

            else:

                recommendations = collaborative_recommend(
                    selected_user,
                    top_n
                )

        elif method == "Hybrid Recommendation":

            if selected_user is None:

                st.error("Please select a valid user.")

            else:

                recommendations = hybrid_recommend(
                    selected_talk,
                    selected_user,
                    top_n,
                    content_weight
                )

    if not recommendations.empty:

        st.success(
            "Recommendations generated successfully!"
        )

        for i, row in recommendations.iterrows():

            original_title = row["Title"]

            english_title = translate_to_english(
                original_title
            )

            english_description = translate_to_english(
                row["Description"]
            )

            st.markdown(
                f"### {i + 1}. {english_title}"
            )

            st.write(english_description)

            if method == "Content-Based":

                st.caption(
                    f"Similarity Score: "
                    f"{row['Similarity Score']}"
                )

            elif method == "Collaborative Filtering":

                st.caption(
                    f"Collaborative Score: "
                    f"{row['Score']}"
                )

            else:

                st.caption(
                    f"Content Score: {row['Content Score']} | "
                    f"Collaborative Score: "
                    f"{row['Collaborative Score']} | "
                    f"Hybrid Score: {row['Hybrid Score']}"
                )

            st.divider()

    else:

        st.warning(
            "No recommendations found. "
            "Check the interaction data, user ID, "
            "and TED Talk ID/title matching."
        )

    if interests:

        st.write(
            "Your selected interests:",
            interests
        )


# =====================================================
# 18. FOOTER
# =====================================================

st.divider()

st.caption(
    "TED Talks Recommendation System | "
    "Content-Based + Collaborative Filtering + "
    "Hybrid Recommendation"
)