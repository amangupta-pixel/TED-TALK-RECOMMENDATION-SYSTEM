import os
import urllib.request
import ast
import joblib
import pandas as pd
import streamlit as st
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

# Page configuration
st.set_page_config(
    page_title="TED Talks Recommendation System",
    page_icon="🎙️",
    layout="wide"
)

# --------------------------------------------------
# Load Custom CSS
# --------------------------------------------------

def load_custom_css():
    with open("assets/style.css", encoding="utf-8") as css_file:
        st.markdown(
            f"<style>{css_file.read()}</style>",
            unsafe_allow_html=True
        )

load_custom_css()

# --------------------------------------------------
# REUSABLE UI COMPONENTS
# --------------------------------------------------

def render_section_heading(icon, title, subtitle):
    section_html = f"""
    <div class="section-heading">
        <div class="section-icon">{icon}</div>

        <div class="section-heading-content">
            <h2 class="section-title">{title}</h2>
            <p class="section-subtitle">{subtitle}</p>
        </div>
    </div>
    """

    st.html(section_html)

# --------------------------------------------------
# LOAD SAVED RECOMMENDATION MODEL ARTIFACTS
# --------------------------------------------------

@st.cache_resource
def load_recommendation_models():

    # Content-Based Model (Task 6)
    tfidf_vectorizer = joblib.load(
        "models/content_based/tfidf_vectorizer.pkl"
    )

    content_vectors = joblib.load(
        "models/content_based/content_vectors.pkl"
    )

    content_metadata = joblib.load(
        "models/content_based/talk_metadata.pkl"
    )

    # Collaborative Filtering Model (Task 8)
    user_item_matrix = joblib.load(
        "models/collaborative_filtering/user_item_matrix.pkl"
    )

    user_similarity_df = joblib.load(
        "models/collaborative_filtering/user_similarity.pkl"
    )

    interactions_df = joblib.load(
        "models/collaborative_filtering/interactions.pkl"
    )

    collaborative_metadata = joblib.load(
        "models/collaborative_filtering/talk_metadata.pkl"
    )

    return (
        tfidf_vectorizer,
        content_vectors,
        content_metadata,
        user_item_matrix,
        user_similarity_df,
        interactions_df,
        collaborative_metadata
    )


(
    tfidf_vectorizer,
    content_vectors,
    content_metadata,
    user_item_matrix,
    user_similarity_df,
    interactions_df,
    collaborative_metadata
) = load_recommendation_models()


# --------------------------------------------------
# PERSONALIZED CONTENT-BASED RECOMMENDATIONS
# --------------------------------------------------


def get_personalized_recommendations(user_ratings, top_n=5, penalty_weight=0.5):

    # Separate positive and negative feedback
    positive_ratings = [
        item for item in user_ratings if item["rating"] >= 4
    ]

    negative_ratings = [
        item for item in user_ratings if item["rating"] <= 2
    ]

    # A positive rating is required to establish user preferences
    if not positive_ratings:
        return pd.DataFrame(
            columns=[
                "talk_id",
                "title",
                "speaker_1",
                "preference_score",
            ]
        )

    # Map rated talk IDs to their vector positions
    talk_id_to_index = {
        talk_id: index
        for index, talk_id in enumerate(content_metadata["talk_id"])
    }

    # Build positive preference profile
    positive_indices = [
        talk_id_to_index[item["talk_id"]]
        for item in positive_ratings
        if item["talk_id"] in talk_id_to_index
    ]

    positive_weights = [
        item["rating"] - 3
        for item in positive_ratings
        if item["talk_id"] in talk_id_to_index
    ]

    positive_vectors = content_vectors[positive_indices]

    positive_similarities = cosine_similarity(
        positive_vectors,
        content_vectors,
    )

    positive_scores = (
        positive_similarities.T @ np.array(positive_weights)
    ) / sum(positive_weights)

    # Build negative feedback penalty
    negative_scores = np.zeros(len(content_metadata))

    negative_indices = [
        talk_id_to_index[item["talk_id"]]
        for item in negative_ratings
        if item["talk_id"] in talk_id_to_index
    ]

    negative_weights = [
        3 - item["rating"]
        for item in negative_ratings
        if item["talk_id"] in talk_id_to_index
    ]

    if negative_indices:
        negative_vectors = content_vectors[negative_indices]

        negative_similarities = cosine_similarity(
            negative_vectors,
            content_vectors,
        )

        negative_scores = (
            negative_similarities.T @ np.array(negative_weights)
        ) / sum(negative_weights)

    # Combine positive preferences and negative feedback
    preference_scores = (
        positive_scores - penalty_weight * negative_scores
    )

    # Create recommendation results
    recommendations = content_metadata[
        ["talk_id", "title", "speaker_1"]
    ].copy()

    recommendations["preference_score"] = preference_scores

    # Exclude every talk already rated by the visitor
    rated_talk_ids = {
        item["talk_id"] for item in user_ratings
    }

    recommendations = recommendations[
        ~recommendations["talk_id"].isin(rated_talk_ids)
    ]

    recommendations = recommendations.sort_values(
        by="preference_score",
        ascending=False,
    ).head(top_n)

    return recommendations.reset_index(drop=True)

# --------------------------------------------------
# COLLABORATIVE FILTERING RECOMMENDATIONS
# --------------------------------------------------

def get_collaborative_recommendations(user_id, top_n=5):

    # Validate user ID
    if user_id not in user_item_matrix.index:
        raise ValueError(
            f"User ID '{user_id}' is not available in the system."
        )

    # Get similarity scores for the selected user
    similar_users = user_similarity_df[user_id].drop(
        user_id
    ).sort_values(ascending=False)

    # Select the five most similar users
    similar_users = similar_users.head(5)

    # Get their ratings
    similar_user_ratings = user_item_matrix.loc[
        similar_users.index
    ]

    # Calculate weighted rating predictions
    weighted_ratings = similar_user_ratings.multiply(
        similar_users, axis=0
    )

    predicted_ratings = (
        weighted_ratings.sum(axis=0) /
        similar_users.sum()
    )

    # Exclude talks already rated by the selected user
    rated_talks = user_item_matrix.loc[user_id]
    rated_talk_ids = rated_talks[
        rated_talks > 0
    ].index

    predicted_ratings = predicted_ratings.drop(
        rated_talk_ids,
        errors="ignore"
    )

    # Sort predictions in descending order
    predicted_ratings = predicted_ratings.sort_values(
        ascending=False
    )

    # Convert results into a DataFrame
    recommendations = pd.DataFrame({
        "talk_id": predicted_ratings.index,
        "predicted_rating": predicted_ratings.values
    })

    # Attach TED Talk titles
    recommendations = recommendations.merge(
        collaborative_metadata[["talk_id", "title"]],
        on="talk_id",
        how="left"
    )

    return recommendations[
        ["talk_id", "title", "predicted_rating"]
    ].head(top_n).reset_index(drop=True)


# --------------------------------------------------
# CONTENT-BASED RECOMMENDATIONS FOR SIMULATED USERS
# --------------------------------------------------

def get_model_content_recommendations(user_id, top_n=5):

    # Validate user ID
    if user_id not in user_item_matrix.index:
        raise ValueError(
            f"User ID '{user_id}' is not available in the system."
        )

    # Get historical interactions of the selected user
    user_interactions = interactions_df[
        interactions_df["user_id"] == user_id
    ]

    # Select positively rated talks
    liked_interactions = user_interactions[
        user_interactions["rating"] >= 4
    ]

    if liked_interactions.empty:
        return pd.DataFrame(
            columns=["talk_id", "title", "content_score"]
        )

    # Get liked talk IDs and rating weights
    liked_talk_ids = liked_interactions["talk_id"].tolist()
    rating_weights = liked_interactions["rating"].values

    # Locate liked talks in content metadata
    seed_indices = content_metadata[
        content_metadata["talk_id"].isin(liked_talk_ids)
    ].index.tolist()

    if not seed_indices:
        return pd.DataFrame(
            columns=["talk_id", "title", "content_score"]
        )

    # Build weighted content profile
    seed_vectors = content_vectors[seed_indices]

    seed_weights = content_metadata.iloc[seed_indices][
        "talk_id"
    ].map(
        dict(zip(liked_talk_ids, rating_weights))
    ).values

    user_profile = seed_vectors.multiply(
        seed_weights.reshape(-1, 1)
    ).sum(axis=0) / seed_weights.sum()

    user_profile = np.asarray(user_profile).reshape(1, -1)

    # Calculate content similarity
    similarity_scores = cosine_similarity(
        user_profile,
        content_vectors
    ).flatten()

    recommendations = content_metadata.copy()
    recommendations["content_score"] = similarity_scores

    # Exclude all talks already rated by the user
    rated_talk_ids = user_item_matrix.loc[user_id]
    rated_talk_ids = rated_talk_ids[
        rated_talk_ids > 0
    ].index

    recommendations = recommendations[
        ~recommendations["talk_id"].isin(rated_talk_ids)
    ]

    recommendations = recommendations.sort_values(
        by="content_score",
        ascending=False
    )

    return recommendations[
        ["talk_id", "title", "content_score"]
    ].head(top_n).reset_index(drop=True)


# --------------------------------------------------
# HYBRID RECOMMENDATION MODEL
# --------------------------------------------------

def hybrid_recommend(user_id, top_n=5, content_weight=0.5):

    if not 0 <= content_weight <= 1:
        raise ValueError("content_weight must be between 0 and 1.")

    if top_n <= 0:
        raise ValueError("top_n must be greater than 0.")

    cf_weight = 1 - content_weight

    # Get recommendations from both models
    content_recommendations = get_model_content_recommendations(
        user_id, top_n=top_n
    )

    cf_recommendations = get_collaborative_recommendations(
        user_id, top_n=top_n
    )

    # Merge both recommendation lists
    hybrid_results = pd.merge(
        content_recommendations,
        cf_recommendations,
        on=["talk_id", "title"],
        how="outer"
    )

    if hybrid_results.empty:
        return hybrid_results

    # Normalize content scores independently
    if not content_recommendations.empty:
        min_content = hybrid_results["content_score"].min()
        max_content = hybrid_results["content_score"].max()

        if max_content > min_content:
            hybrid_results["normalized_content"] = (
                hybrid_results["content_score"] - min_content
            ) / (max_content - min_content)
        else:
            hybrid_results["normalized_content"] = (
                hybrid_results["content_score"].notna().astype(float)
            )
    else:
        hybrid_results["normalized_content"] = 0.0

    # Normalize collaborative filtering scores independently
    if not cf_recommendations.empty:
        min_cf = hybrid_results["predicted_rating"].min()
        max_cf = hybrid_results["predicted_rating"].max()

        if max_cf > min_cf:
            hybrid_results["normalized_cf"] = (
                hybrid_results["predicted_rating"] - min_cf
            ) / (max_cf - min_cf)
        else:
            hybrid_results["normalized_cf"] = (
                hybrid_results["predicted_rating"].notna().astype(float)
            )
    else:
        hybrid_results["normalized_cf"] = 0.0

    # Replace missing normalized scores with zero
    hybrid_results["normalized_content"] = (
        hybrid_results["normalized_content"].fillna(0)
    )

    hybrid_results["normalized_cf"] = (
        hybrid_results["normalized_cf"].fillna(0)
    )

    # Calculate weighted hybrid score
    hybrid_results["hybrid_score"] = (
        content_weight * hybrid_results["normalized_content"]
        + cf_weight * hybrid_results["normalized_cf"]
    )

    # Sort and return final recommendations
    hybrid_results = hybrid_results.sort_values(
        by="hybrid_score",
        ascending=False
    )

    return hybrid_results[
        [
            "talk_id",
            "title",
            "content_score",
            "predicted_rating",
            "hybrid_score"
        ]
    ].head(top_n).reset_index(drop=True)


# --------------------------------------------------
# MODERN APPLICATION HERO SECTION
# --------------------------------------------------

hero_html = """
<div class="hero-section">
    <div class="hero-eyebrow">
        🎙️ TED DISCOVER
    </div>

    <h1 class="hero-title">
        Discover Ideas.<br>
        Explore New Perspectives.
    </h1>

    <p class="hero-description">
        Your personal gateway to inspiring TED Talks.
        Explore topics you love, share your preferences,
        and discover ideas recommended through machine learning.
    </p>

    <div class="hero-highlights">
        <div class="hero-highlight">📚 4,000+ TED Talks</div>
        <div class="hero-highlight">🤖 AI-Powered Discovery</div>
        <div class="hero-highlight">🎯 Personalised Suggestions</div>
    </div>
</div>
"""

st.html(hero_html)

# --------------------------------------------------
# APPLICATION STATISTICS CARDS
# --------------------------------------------------

stats_html = """
<div class="stats-grid">

    <div class="stat-card">
        <div class="stat-icon">📚</div>
        <div class="stat-value">4,005+</div>
        <div class="stat-label">TED Talks Available</div>
    </div>

    <div class="stat-card">
        <div class="stat-icon">🧠</div>
        <div class="stat-value">3</div>
        <div class="stat-label">Recommendation Methods</div>
    </div>

    <div class="stat-card">
        <div class="stat-icon">⚡</div>
        <div class="stat-value">50 / 50</div>
        <div class="stat-label">Hybrid Model Weighting</div>
    </div>

    <div class="stat-card">
        <div class="stat-icon">🎯</div>
        <div class="stat-value">Personal</div>
        <div class="stat-label">Tailored Talk Discovery</div>
    </div>

</div>
"""

st.html(stats_html)

st.divider()

# About the application
render_section_heading(
    "🧠",
    "About the Recommendation System",
    "Understand how machine learning helps you discover relevant TED Talks."
)

st.write(
    """
    The application combines two recommendation approaches:

    **1. Content-Based Filtering**

    Recommends TED Talks based on their titles, descriptions, topics,
    and transcripts.

    **2. Collaborative Filtering**

    Recommends TED Talks by analyzing user preferences and interaction patterns.

    **3. Hybrid Recommendation**

    Combines both approaches to generate personalized recommendations.
    """
)

st.divider()

# Features
render_section_heading(
    "✨",
    "Application Features",
    "Explore the key capabilities that make TED Talk discovery smarter and more personalised."
)

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("🔍 Explore TED Talks")
    st.write(
    "Discover TED Talks by selecting your preferred topics "
    "and exploring relevant talks from the catalogue."
    )

with col2:
    st.subheader("🎯 Personalized Suggestions")
    st.write("Get recommendations based on content and user preferences.")

with col3:
    st.subheader("🤖 AI-Powered Recommendations")
    st.write("Explore recommendations generated using machine learning models.")

st.divider()

# --------------------------------------------------
# USER INTEREST SELECTION
# --------------------------------------------------

render_section_heading(
    "🎯",
    "Choose Your Interests",
    "Select the topics you enjoy to receive more relevant and personalised TED Talk recommendations."
)

st.write(
    "Choose the topics you are interested in "
    "to personalize your TED Talk discovery experience."
)

available_interests = [
    "Science",
    "Technology",
    "Education",
    "Arts & Creativity",
    "Health & Psychology",
    "Environment",
    "Business",
    "Psychology",
    "Communication",
    "Design"
]

interest_topic_mapping = {
    "Science": [
        "science", "biology", "medicine", "brain",
        "medical research", "human body"
    ],

    "Technology": [
        "technology", "innovation", "invention",
        "computers", "engineering", "future"
    ],

    "Education": [
        "education", "ted-ed", "children"
    ],

    "Arts & Creativity": [
        "art", "creativity", "music", "storytelling",
        "animation", "entertainment"
    ],

    "Health & Psychology": [
        "health", "health care", "medicine", "brain",
        "psychology", "medical research", "human body"
    ],

    "Environment": [
        "environment", "climate change", "nature",
        "animals", "global issues"
    ],

    "Business": [
        "business", "economics", "innovation"
    ],

    "Psychology": [
        "psychology", "brain", "identity", "personal growth"
    ],

    "Communication": [
        "communication", "storytelling", "collaboration"
    ],

    "Design": [
        "design", "animation"
    ]
}

selected_interests = st.multiselect(
    "Choose your preferred topics:",
    options=available_interests,
    placeholder="Select one or more interests..."
)

if selected_interests:
    st.success(
        "Your selected interests: "
        + ", ".join(selected_interests)
    )
else:
    st.info("Please select at least one interest to explore TED Talks.")


# --------------------------------------------------
# LOAD TED TALKS DATASET
# --------------------------------------------------

DATASET_PATH = "data/processed/ted_talks_cleaned.csv"

DATASET_URL = (
    "https://github.com/springboardmentor098/"
    "TED-TALK-RECOMMENDATION-SYSTEM/releases/download/"
    "dataset-v1.0/ted_talks_cleaned.csv"
)

EXPECTED_SHA256 = (
    "427eedb6df6591b3ae61a1ce7b988e36"
    "f680cd7823b31eafcc24fd68725fd2bd"
)

def ensure_dataset_available():

    # Create the required directory if it does not exist
    os.makedirs(
        os.path.dirname(DATASET_PATH),
        exist_ok=True
    )

    # Download only when the dataset is missing or empty
    if (
        not os.path.exists(DATASET_PATH)
        or os.path.getsize(DATASET_PATH) == 0
    ):

        temp_path = DATASET_PATH + ".download"

        try:

            with st.spinner(
                "Downloading TED Talks dataset... Please wait."
            ):

                urllib.request.urlretrieve(
                    DATASET_URL,
                    temp_path
                )

            # Verify downloaded dataset using SHA-256
            import hashlib

            sha256 = hashlib.sha256()

            with open(temp_path, "rb") as file:

                for chunk in iter(
                    lambda: file.read(1024 * 1024),
                    b""
                ):
                    sha256.update(chunk)

            if sha256.hexdigest() != EXPECTED_SHA256:

                raise ValueError(
                    "Dataset integrity verification failed."
                )

            # Move verified file to the expected location
            os.replace(
                temp_path,
                DATASET_PATH
            )

        except Exception:

            if os.path.exists(temp_path):
                os.remove(temp_path)

            raise


@st.cache_data
def load_ted_data():

    ensure_dataset_available()

    df = pd.read_csv(DATASET_PATH)

    # Correct common UTF-8 text encoding issues
    def fix_encoding(text):

        if not isinstance(text, str):
            return text

        try:
            if any(marker in text for marker in ["â€", "Ã", "Â"]):
                return text.encode("cp1252").decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            pass

        return text

    # Apply correction to text columns only
    text_columns = df.select_dtypes(
        include=["object"]
    ).columns

    for column in text_columns:
        df[column] = df[column].apply(fix_encoding)

    df["topics_list"] = df["topics"].apply(
        lambda x: ast.literal_eval(x) if pd.notna(x) else []
    )

    return df

# --------------------------------------------------
# EXPLORE TED TALKS BASED ON SELECTED INTERESTS
# --------------------------------------------------

st.divider()

render_section_heading(
    "📚",
    "Explore TED Talks",
    "Browse talks from the dataset, explore their details, and rate the talks you discover."
)

ted_df = pd.DataFrame(
    columns=["talk_id", "url", "speaker_1"]
)

try:

    ted_df = load_ted_data()

    if selected_interests:

        # Collect topic tags associated with selected interests
        selected_topic_tags = {
            topic.lower()
            for interest in selected_interests
            for topic in interest_topic_mapping[interest]
        }

        # Filter talks using the selected interest tags
        filtered_df = ted_df[
            ted_df["topics_list"].apply(
                lambda topics: any(
                    str(topic).strip().lower() in selected_topic_tags
                    for topic in topics
                )
            )
        ]

        # Remove duplicate titles from dropdown options
        available_titles = (
            filtered_df["title"]
            .dropna()
            .drop_duplicates()
            .tolist()
        )

        st.write(
            f"TED Talks matching your interests: {len(available_titles)}"
        )

        if available_titles:

            # User selects a talk from the filtered catalogue
            selected_title = st.selectbox(
                "Choose a TED Talk:",
                options=available_titles,
                index=None,
                placeholder="Select a TED Talk..."
            )

            if selected_title:

                # Retrieve the selected talk from filtered results
                selected_talk = filtered_df[
                    filtered_df["title"] == selected_title
                ].iloc[0]

                st.divider()
                                
                # ------------------------------------------
                # SELECTED TED TALK DETAILS CARD
                # ------------------------------------------

                duration_minutes = selected_talk["duration"] / 60

                with st.container(border=True):

                    st.markdown("#### 🎙️ Selected TED Talk")

                    st.markdown(
                        f"### {selected_talk['title']}"
                    )

                    # Talk metadata
                    speaker_col, duration_col = st.columns(2)

                    with speaker_col:
                        st.caption("🎤 SPEAKER")
                        st.markdown(f"**{selected_talk['speaker_1']}**")

                    with duration_col:
                        st.caption("⏱️ DURATION")
                        st.markdown(f"**{duration_minutes:.2f} minutes**")

                    st.divider()

                    st.markdown("**About this talk**")

                    st.write(selected_talk["description"])

                    if pd.notna(selected_talk["url"]):
                        st.link_button(
                            "▶ Watch TED Talk",
                            selected_talk["url"],
                            use_container_width=True
                        )

                
                # ------------------------------------------
                # RATE THE SELECTED TED TALK
                # ------------------------------------------

                st.divider()

                # ------------------------------------------
                # RATING INTERFACE CARD
                # ------------------------------------------

                with st.container(border=True):

                    st.markdown("#### ⭐ Rate This TED Talk")

                    st.write(
                        "How interested are you in this particular TED Talk?"
                    )

                    rating_value = st.slider(
                        "Your Rating:",
                        min_value=1,
                        max_value=5,
                        value=3,
                        help="1 = Not Interested, 5 = Highly Interested",
                        key=f"rating_{selected_talk['talk_id']}"
                    )

                    if st.button(
                        "Submit Rating",
                        key=f"submit_{selected_talk['talk_id']}"
                    ):

                        if "user_ratings" not in st.session_state:
                            st.session_state.user_ratings = []

                        talk_id = selected_talk["talk_id"]

                        # Check whether this talk has already been rated
                        existing_rating = next(
                            (
                                item for item in st.session_state.user_ratings
                                if item["talk_id"] == talk_id
                            ),
                            None
                        )

                        if existing_rating:

                            # Update the existing rating
                            existing_rating["rating"] = rating_value

                            st.success(
                                f"Your rating for '{selected_title}' "
                                f"has been updated to {rating_value}/5!"
                            )

                        else:

                            # Store a new rating
                            st.session_state.user_ratings.append({
                                "talk_id": talk_id,
                                "talk_title": selected_title,
                                "rating": rating_value
                            })

                            st.success(
                                f"Your rating of {rating_value}/5 "
                                f"for '{selected_title}' has been recorded!"
                            )


        else:

            st.warning(
                "No TED Talks found for the selected interests. "
                "Please try selecting different interests."
            )

    else:

        st.info(
            "Select one or more interests above to view "
            "relevant TED Talks."
        )


except FileNotFoundError:

    st.error(
        "TED Talks dataset not found. "
        "Please check the dataset path."
    )

except Exception as e:

    st.error(f"An error occurred: {e}")

# --------------------------------------------------
# DISPLAY SUBMITTED RATINGS
# --------------------------------------------------

if st.session_state.get("user_ratings"):

    st.divider()

    st.subheader("📋 Your Submitted Ratings")

    st.caption(
    "Your ratings are stored temporarily during this session "
    "and are not permanently saved."
    )

    ratings_df = pd.DataFrame(
        st.session_state.user_ratings
    )

    
    for _, row in ratings_df.iterrows():

        with st.container(border=True):

            st.markdown(f"**{row['talk_title']}**")

            st.caption(f"⭐ Your Rating: {row['rating']} / 5")

# --------------------------------------------------
# PERSONALIZED RECOMMENDATIONS DISPLAY
# --------------------------------------------------

st.divider()

render_section_heading(
    "🤖",
    "Your Personalized Recommendations",
    "Discover TED Talks selected according to your interests and submitted ratings."
)


if "user_ratings" in st.session_state and st.session_state.user_ratings:

    user_ratings = st.session_state.user_ratings

    # Generate personalized recommendations
    recommendations = get_personalized_recommendations(
        user_ratings,
        top_n=5,
    )

    has_positive_rating = any(
        item["rating"] >= 4 for item in user_ratings
    )

    has_informative_rating = any(
        item["rating"] != 3 for item in user_ratings
    )

    if not has_informative_rating:
        st.info(
            "Your ratings are currently neutral. "
            "Please rate at least one TED Talk with 1, 2, 4 or 5 "
            "to help us understand your preferences."
        )

    elif not has_positive_rating:
        st.info(
            "Your ratings have been recorded. To generate "
            "personalized recommendations, please rate at least "
            "one TED Talk with 4 or 5 stars so we can identify "
            "content you enjoy. Your low ratings will help us "
            "avoid similar content once a positive preference "
            "is available."
        )

    elif recommendations.empty:
        st.warning(
            "No personalized recommendations are available yet."
        )

    else:
        st.success(
            "Here are your personalized TED Talk recommendations!"
        )

        
        for _, row in recommendations.iterrows():

            with st.container(border=True):

                st.markdown(f"### 🎙️ {row['title']}")

                # Talk metadata
                speaker_col, score_col = st.columns(2)

                with speaker_col:
                    st.caption("🎤 SPEAKER")
                    st.markdown(f"**{row['speaker_1']}**")

                with score_col:
                    st.caption("⭐ PREFERENCE SCORE")
                    st.markdown(
                        f"**{row['preference_score']:.4f}**"
                    )

                st.caption(
                    "This is a ranking score based on similarity to your positively "
                    "rated talks, reduced by similarity to your negatively rated talks. "
                    "A higher score indicates a stronger match; it is not a probability."
                )

                talk_url = ted_df.loc[
                    ted_df["talk_id"] == row["talk_id"], "url"
                ]

                if not talk_url.empty:
                    st.link_button(
                        "▶ Watch TED Talk",
                        talk_url.iloc[0],
                        use_container_width=True
                    )

            st.divider()

else:
    st.info(
        "Rate some TED Talks above to receive personalized "
        "recommendations."
    )

# --------------------------------------------------
# Hybrid Recommendation Demo (Simulated Users)
# --------------------------------------------------

st.divider()
render_section_heading(
    "⚡",
    "Hybrid Recommendation Demo",
    "Explore how content-based and collaborative filtering work together to generate recommendations."
)

st.write(
    "Explore recommendations generated by combining "
    "Content-Based Filtering and Collaborative Filtering."
)

st.caption(
    "Note: These recommendations use pre-generated simulated "
    "user profiles. They are separate from the current visitor's ratings."
)


selected_demo_user = st.selectbox(
    "Choose a demo user profile:",
    options=list(user_item_matrix.index),
    index=None,
    placeholder="Select a simulated user...",
    key="hybrid_demo_user"
)

if selected_demo_user:

    demo_recommendations = hybrid_recommend(
        user_id=selected_demo_user,
        top_n=5,
        content_weight=0.5
    )

    if demo_recommendations.empty:

        st.warning("No hybrid recommendations available for this user.")

    else:

        st.success(
            f"Top 5 hybrid recommendations for {selected_demo_user}"
        )

        
        for index, talk in demo_recommendations.iterrows():

            with st.container(border=True):

                st.markdown(
                    f"### {index + 1}. 🎙️ {talk['title']}"
                )

                matching_talk = ted_df[
                    ted_df["talk_id"] == talk["talk_id"]
                ]

                if not matching_talk.empty:

                    talk_details = matching_talk.iloc[0]

                    st.caption("🎤 SPEAKER")
                    st.markdown(f"**{talk_details['speaker_1']}**")

                    if pd.notna(talk_details["url"]):
                        st.link_button(
                            "▶ Watch TED Talk",
                            talk_details["url"],
                            use_container_width=True
                        )

                st.divider()

                # Content-Based Filtering Score
                st.markdown("**🧠 Content Similarity**")

                if pd.notna(talk["content_score"]):

                    st.markdown(
                        f"**{talk['content_score']:.4f}**"
                    )

                    st.caption(
                        "Measures how closely this talk matches the selected user's "
                        "previously liked talks based on their content."
                    )

                else:
                    st.write("Not available")

                # Collaborative Filtering Score
                st.markdown("**👥 Collaborative Predicted Rating**")

                if pd.notna(talk["predicted_rating"]):

                    st.markdown(
                        f"**{talk['predicted_rating']:.4f}**"
                    )

                    st.caption(
                        "Estimated rating based on the preferences of similar simulated users."
                    )

                else:
                    st.write("Not available")

                st.divider()

                # Final Hybrid Score
                st.markdown("**⚡ Hybrid Score**")

                st.markdown(
                    f"### {talk['hybrid_score']:.4f}"
                )

                st.caption(
                    "Final ranking score calculated by combining normalized "
                    "content-based and collaborative filtering scores with equal weights."
                )

else:
    st.info(
        "Please select a simulated user profile from the dropdown "
        "to explore hybrid recommendations."
    )
