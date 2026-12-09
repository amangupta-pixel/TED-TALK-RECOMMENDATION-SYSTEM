# AI Personalized TED Talks Recommendation System

An AI-based TED Talks recommendation system that combines **Content-Based Filtering** and **Collaborative Filtering** to generate relevant and personalized TED Talk recommendations.

The project uses Python, Natural Language Processing (NLP), TF-IDF vectorization, cosine similarity, user interaction data, and a Hybrid Recommendation Model. A Streamlit application provides an interactive interface for exploring TED Talks, submitting ratings, and viewing recommendations.

## Project Overview

TED offers talks covering a wide range of subjects. Finding talks relevant to a user's interests and preferences can be challenging when the available collection is large.

This project develops a recommendation system using two complementary approaches:

- **Content-Based Filtering:** Recommends TED Talks based on the textual content of talks that a user has positively rated.
- **Collaborative Filtering:** Generates recommendations using rating patterns from users with similar preferences.
- **Hybrid Recommendation:** Combines Content-Based Filtering and Collaborative Filtering using weighted scoring to produce a final ranked list.

The system uses the talk title, topics, description, and transcript to create a combined text representation. TF-IDF converts this text into numerical feature vectors, and cosine similarity measures textual similarity between talks.

A simulated user interaction dataset is also used to develop and demonstrate Collaborative Filtering and Hybrid Recommendation.

The Streamlit application allows visitors to explore TED Talks, submit ratings, and receive personalized content-based recommendations. A separate hybrid recommendation demonstration allows users to explore recommendations generated from pre-generated simulated user profiles.

> **Project scope:** Visitor ratings are used for personalized Content-Based recommendations. The Hybrid Recommendation demonstration uses simulated user profiles and their historical interactions; it does not directly use the current visitor's submitted ratings.

## Objectives

- Collect and inspect a TED Talks dataset.
- Explore data structure, quality, text characteristics, and topic distribution.
- Clean and preprocess text fields while retaining useful original information.
- Combine relevant text fields into a single representation for each talk.
- Convert talk text into numerical features using TF-IDF.
- Compare talks using cosine similarity.
- Develop a reusable Content-Based Recommendation Engine.
- Prepare simulated user interaction data and a user-item matrix.
- Implement a user-based Collaborative Filtering model.
- Develop a Hybrid Recommendation Model combining both recommendation approaches.
- Evaluate recommendation models using ranking metrics.
- Develop an interactive Streamlit application.
- Allow users to explore TED Talks, submit ratings, and view personalized recommendations.
- Test the application and document its implementation, limitations, and usage.

## Technology Stack

- **Language:** Python
- **Development environment:** Visual Studio Code, Jupyter Notebook, and Conda
- **Data handling:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **NLP and text processing:** NLTK
- **Feature extraction:** Scikit-learn (`TfidfVectorizer`)
- **Similarity measurement:** Scikit-learn (`cosine_similarity`)
- **Recommendation techniques:** Content-Based Filtering, User-Based Collaborative Filtering, and Hybrid Recommendation
- **Model persistence:** Joblib
- **Application development:** Streamlit

The exact installed package versions are maintained in `requirements.txt`.

## Project Structure

The repository is organized into directories for datasets, notebooks, saved recommendation model artifacts, and the Streamlit application.

```text
TED-TALK-RECOMMENDATION-SYSTEM/
│
├── data/
│   ├── raw/
│   │   └── ted_talks.csv
│   │
│   ├── processed/
│   │   ├── ted_talks_eda.csv
│   │   ├── ted_talks_quality_checked.csv
│   │   └── ted_talks_cleaned.csv
│   │
│   └── interaction/
│       ├── user_interactions.csv
│       └── user_item_matrix.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_EDA_data_quality.ipynb
│   ├── 03_data_cleaning.ipynb
│   ├── 04_tfidf_vectorization.ipynb
│   ├── 05_content_based_recommendation.ipynb
│   ├── 06_feature_selection.ipynb
│   ├── 07_user_interaction_data.ipynb
│   ├── 08_collaborative_filtering.ipynb
│   ├── 09_hybrid_recommendation.ipynb
│   └── 10_model_evaluation.ipynb
│
├── models/
│   ├── content_based/
│   └── collaborative_filtering/
│
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── venv/                  # Local Python environment; not required in version control
└── .vscode/               # Editor configuration, if applicable
```

The `models/` directory contains saved artifacts used by the Streamlit application. The exact files are generated during the corresponding model-development tasks.

> This structure represents the project's intended organization. Verify the actual filenames and directories in your local repository before committing the README. Do not commit the local `venv/` environment or large generated datasets unless repository instructions specifically require them.

## Project Workflow and Tasks

### Task 1 — Environment Setup and TED Talks Dataset Collection

## Installation and Environment Setup

Follow these steps to set up and run the project locally.

### 1. Clone the Repository

```bash
git clone https://github.com/springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM/tree/Aman_Gupta
cd TED-TALK-RECOMMENDATION-SYSTEM
```

### 2. Create a Conda Environment

Create a Python 3.11 environment:

```bash
conda create -p venv python=3.11 -y
```

### 3. Activate the Environment

```bash
conda activate venv/
```

### 4. Install Dependencies

Install all required project dependencies using the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

### 5. Run the Streamlit Application

From the project's root directory, execute:

```bash
python -m streamlit run app.py
```

Streamlit will start the application and provide a local URL, usually:

```text
http://localhost:8501
```

Open this URL in your browser to access the TED Talks Recommendation System.

### Important Notes

- Use Python 3.11 for the project environment.
- Ensure the required dataset is available at `data/processed/ted_talks_cleaned.csv`.
- Ensure the saved model artifacts are present in their respective directories under `models/`.
- Do not commit your local `venv/` environment to the GitHub repository.
- The application uses the saved recommendation model artifacts; these must be generated through the corresponding project notebooks or otherwise made available before running the application.

## Technical Documentation

### 1. System Workflow

The recommendation system follows a sequence of data processing, model development, evaluation, and application integration steps.

1. **Data Collection:** Load the TED Talks dataset containing talk titles, speakers, topics, descriptions, transcripts, and other relevant information.
2. **Exploratory Data Analysis:** Examine the dataset structure, missing values, duplicate records, text characteristics, and topic distribution.
3. **Data Preprocessing:** Clean and preprocess textual fields to prepare the data for feature extraction.
4. **Feature Extraction:** Apply TF-IDF vectorization to transform the combined textual information into numerical feature vectors.
5. **Content-Based Filtering:** Calculate cosine similarity between TED Talks and generate recommendations based on positively rated talks.
6. **User Interaction Data:** Prepare simulated user ratings and construct a user-item interaction matrix.
7. **Collaborative Filtering:** Calculate user similarity and predict ratings based on the preferences of similar users.
8. **Hybrid Recommendation:** Combine normalized Content-Based and Collaborative Filtering scores using a weighted scoring approach.
9. **Model Evaluation:** Evaluate recommendation performance using ranking metrics such as Precision@K and Recall@K.
10. **Application Integration:** Load the saved model artifacts into the Streamlit application and display recommendations through an interactive interface.

### 2. Recommendation Approaches

#### Content-Based Filtering

Content-Based Filtering recommends TED Talks by comparing their textual features with talks that a user has positively rated.

- Uses TF-IDF feature vectors.
- Measures similarity using cosine similarity.
- Considers positive ratings of 4 or 5 to build the user's preference profile.
- Uses negative ratings of 1 or 2 as negative feedback.
- Ignores neutral ratings of 3.
- Excludes talks that the user has already rated.

#### Collaborative Filtering

User-Based Collaborative Filtering identifies users with similar rating patterns.

- Uses the simulated user-item rating matrix.
- Calculates user similarity using cosine similarity.
- Identifies similar users.
- Predicts ratings using the ratings provided by similar users.
- Excludes talks already rated by the selected user.

#### Hybrid Recommendation

The Hybrid Recommendation Model combines Content-Based Filtering and Collaborative Filtering.

The default model uses equal weights for both approaches:

\[
HybridScore = 0.5 \times ContentScore
+ 0.5 \times CFScore
\]

The component scores are normalized before combining them. If a recommendation appears in only one component's result list, its missing normalized component score is treated as zero.

### 3. Streamlit Application

The Streamlit application provides the user interface for interacting with the recommendation system.

Its main functionalities include:

- Exploring TED Talks based on selected interests.
- Viewing talk information, including title, speaker, duration, and description.
- Opening the original TED Talk using its URL.
- Submitting ratings from 1 to 5.
- Viewing previously submitted ratings during the current session.
- Receiving personalized Content-Based recommendations.
- Exploring Hybrid recommendations using pre-generated simulated user profiles.

**Note:** Visitor ratings are used by the personalized Content-Based recommendation feature. The Hybrid Recommendation demonstration uses the project's simulated user interaction data and is separate from the visitor's submitted ratings.

### 4. Model Artifacts

The application loads previously saved model artifacts using Joblib.

The artifacts are organized into the following directories:

- `models/content_based/` — TF-IDF vectorizer, content feature vectors, and talk metadata.
- `models/collaborative_filtering/` — user-item matrix, user similarity data, interaction data, and talk metadata.

These artifacts allow the application to use trained or precomputed recommendation components without repeating the complete model-development process every time it starts.

### 5. Limitations

- User interaction data is simulated and does not represent actual TED Talk viewing behavior.
- The collaborative and hybrid recommendation approaches are demonstrated using a relatively small simulated dataset.
- Visitor ratings are stored in Streamlit session state and are not permanently saved.
- The Hybrid Recommendation demonstration does not directly incorporate the current visitor's submitted ratings.
- Recommendation quality may improve with a larger dataset and real user interaction history.

**Objective:** Prepare the development environment, collect the dataset, and perform an initial inspection before analysis.

**Work completed:**

1. Set up the project using Python, VS Code, and Jupyter Notebook.
2. Prepared the project directories for raw data, processed data, and notebooks.
3. Collected the TED Talks dataset from Kaggle and stored the original file in `data/raw/ted_talks.csv`.
4. Selected the fields required for recommendation: `talk_id`, `title`, `speaker_1`, `duration`, `topics`, `url`, `description`, and `transcript`.
5. Performed an initial inspection of the dataset, including its dimensions, columns, data types, missing values, duplicate records, and talk identifiers.

**Notebook:** `notebooks/01_data_exploration.ipynb`

### Task 2 — Exploratory Data Analysis (EDA) and Data Quality Assessment

**Objective:** Understand the dataset's structure and quality, explore text characteristics and topic distribution, and identify issues to consider during cleaning.

**Activities:**

1. **Dataset summary:** Examine the number of records and columns, column names, data types, descriptive statistics, and unique talk identifiers.
2. **Missing values and duplicates:** Calculate missing-value counts and percentages, identify duplicate rows or repeated identifiers, and inspect missing or empty values in important fields such as titles, descriptions, topics, transcripts, and URLs.
3. **Text analysis:** Examine description and transcript lengths, calculate word counts, identify empty or unusually short text, and visualize transcript-length distributions where applicable.
4. **Topic analysis:** Identify frequently occurring TED Talk topics, visualize the most common topics, and inspect how topic values are stored and processed.
5. **Additional data analysis:** Explore fields such as duration or views if they are available in the dataset. Record relevant statistics, visualizations, and observations. An analysis is only applicable when the corresponding field exists.

**Notebook:** `notebooks/02_EDA_data_quality.ipynb`

**Output:** EDA and data-quality intermediate files are stored in `data/processed/`, including `ted_talks_eda.csv` and `ted_talks_quality_checked.csv`.

### Task 3 — Data Cleaning and Text Preprocessing

**Objective:** Prepare consistent text data for feature extraction while preserving the original dataset and useful source columns.

**Activities:**

1. **Load and review:** Load the raw dataset and use the findings from Task 2 to identify fields requiring attention.
2. **Handle missing values:** Inspect missing and empty values in important fields and handle them according to their purpose. A missing transcript does not automatically make a talk unusable if other useful text is available.
3. **Check duplicates:** Identify exact duplicate rows and inspect repeated talk identifiers or URLs before deciding whether records should be removed.
4. **Clean text fields:** Create cleaned versions of relevant text fields. Preprocessing includes appropriate lowercasing, whitespace normalization, handling of empty or missing text, and suitable HTML/text cleanup without removing meaningful content.
5. **Create combined text:** Build `combined_text` by combining the cleaned title, topics, description, and transcript. This provides a single text field for content-based feature extraction.
6. **Save the cleaned data:** Export the resulting dataset to `data/processed/ted_talks_cleaned.csv` without overwriting the raw source file.

The cleaned dataset retains the original fields alongside cleaned text columns, making it possible to use processed text for analysis while displaying readable original titles and speaker names in recommendation results.

**Notebook:** `notebooks/03_data_cleaning.ipynb`

**Output:** `data/processed/ted_talks_cleaned.csv`

### Task 4 — Text Vectorization Using TF-IDF and Similarity Analysis

**Objective:** Convert the cleaned text into numerical features, compare TED Talks using cosine similarity, generate sample recommendations, and examine the strengths and limitations of the approach.

**Activity 1 — Review the cleaned dataset**

- Load `data/processed/ted_talks_cleaned.csv`.
- Inspect the available columns and confirm that the required text fields are present.
- Check the number of usable talk records.

**Activity 2 — Implement TF-IDF vectorization**

- Preprocess the `combined_text` content for vectorization, including tokenization, stop-word removal, and stemming as implemented in the notebook.
- Use Scikit-learn's `TfidfVectorizer` to convert the processed talk text into a TF-IDF feature matrix.
- Inspect the vocabulary and matrix dimensions and understand that rows represent talks, columns represent vocabulary features, and values represent TF-IDF weights.

**Recorded result:** The TF-IDF matrix has a shape of **(4,005, 10,000)**, representing 4,005 talks and 10,000 vocabulary features.

**Activity 3 — Perform similarity analysis**

- Calculate pairwise cosine similarity between the TF-IDF talk vectors.
- Examine similarity scores for selected talks.
- Identify the most similar talks by ranking their scores.
- Exclude the selected talk itself from its recommendations because its similarity with itself is 1.0 and it is not a useful recommendation.

**Recorded result:** The similarity matrix has a shape of **(4,005, 4,005)**, with one row and one column for each talk.

**Activity 4 — Generate sample recommendations**

- Select at least three different TED Talks.
- Generate the five highest-ranked similar talks for each selected talk, excluding the selected talk itself.
- Record the selected talk, recommended talk titles, speaker names, ranks, and similarity scores.
- Manually review whether the recommendations appear relevant.

**Sample evaluation:** Recommendations were generated for *Averting the climate crisis*, *Black Men Ski*, and *How I swam the North Pole*. The climate-crisis and North-Pole swimming examples showed several apparently related recommendations, while the *Black Men Ski* example included recommendations whose relevance was mixed. These observations were based on the displayed titles and should be checked against descriptions or transcripts for a deeper review.

**Activity 5 — Analyze limitations**

The sample review highlighted several limitations:

- Shared words can cause talks with different main subjects to appear similar.
- Related talks that use different vocabulary may receive lower similarity scores.
- TF-IDF represents word importance but does not fully understand context, intent, or semantic meaning.
- Similarity scores rank textual matches; they do not guarantee that a user will like or find a recommendation useful.
- The current content-based approach does not incorporate individual user preferences, viewing history, or feedback.

**Notebook:** `notebooks/04_tfidf_vectorization.ipynb`

### Task 5 — Content-Based TED Talks Recommendation Engine

**Objective:** Develop a reusable Python recommendation function that accepts a TED Talk title and returns the five most similar TED Talks based on their textual content.

This task builds on the TF-IDF vectors and cosine similarity approach developed in Task 4. The recommendation logic is organized into a reusable function so recommendations can be generated for different talks without repeating the complete vectorization and similarity-calculation process each time.

**Activities:**

1. **Load the cleaned dataset:** Load `data/processed/ted_talks_cleaned.csv` and verify that the required talk titles and processed text are available.
2. **Prepare TF-IDF representations:** Generate TF-IDF vectors from the processed talk text. This preparation is performed as part of system setup, not every time a user requests recommendations.
3. **Calculate cosine similarity:** Calculate the similarity matrix so that each talk can be compared with the others.
4. **Create a reusable recommendation function:** Implement `recommend_talks(title, top_n=5)`. The function identifies the selected talk, retrieves its similarity scores, excludes the selected talk itself, and returns the top `top_n` recommendations.
5. **Handle invalid titles:** Handle a title that does not exist in the dataset appropriately, rather than returning misleading recommendations or failing unexpectedly.
6. **Test different titles:** Call the function with different TED Talk titles and inspect the returned recommendations.
7. **Display readable results:** Present recommended talk titles and relevant details, together with similarity scores, in a Pandas DataFrame.
8. **Document observations and review questions:** Record what the test cases demonstrate and explain the recommendation logic discussed during the review session.

**Important implementation principle:** TF-IDF vectorization and cosine similarity calculation should be performed once when preparing the recommendation system. The reusable function should use the prepared vectors and similarity matrix for subsequent title-based requests.

**Notebook:** `notebooks/05_content_based_recommendation.ipynb`

**Submission requirements:**
- Submit the completed notebook with its execution outputs.
- Include screenshots demonstrating successful test cases.
- Ensure that the function is reusable, clearly organized, and handles invalid TED Talk titles appropriately.

## Notes

- Keep the raw dataset unchanged in `data/raw/`.
- Run the notebooks in workflow order so that each processed output is available to the next stage.
- The row order of the DataFrame used for displaying recommendations must remain aligned with the row order used to create the TF-IDF matrix and similarity matrix.
- The selected talk's own similarity score must be excluded when generating recommendations.
- In Task 5, prepare the TF-IDF vectors and similarity matrix once; subsequent calls to `recommend_talks(title, top_n=5)` should reuse them rather than recalculating them for every request.
- The recommendation function should handle titles that are not present in the dataset and return readable recommendation results.
- Similarity scores are not percentages and should not be interpreted as measures of user satisfaction.
- Do not commit the local `venv/` environment or large generated dataset files unless repository instructions explicitly require them.

### Task 6 — Feature Selection and Recommendation Quality Evaluation

In this task, four different feature combinations were experimented with to evaluate their impact on TED Talk recommendation quality using TF-IDF vectorization and cosine similarity.

The experiments were conducted using five sample TED Talks:

1. Letting go of God
2. Do schools kill creativity?
3. My wish: A global day of film
4. The birth of Wikipedia
5. Improvising on piano, aged 14

The following observations were made:

- **Experiment 1 – Title Only:** Recommendations were primarily influenced by overlapping words in TED Talk titles. Although some relevant talks were identified, several recommendations shared individual words without necessarily discussing similar subjects. This indicated that titles alone provide limited information for generating meaningful recommendations.

- **Experiment 2 – Title + Tags:** Adding topics improved recommendation relevance by introducing additional subject-related information. Recommendations became more closely associated with the original talk's theme, particularly for religion, films and online collaboration. This demonstrated the importance of topic information in content-based recommendation.

- **Experiment 3 – Title + Description + Tags:** Including descriptions provided additional contextual information and improved recommendations for certain topics, particularly education. However, some unrelated recommendations were still generated, suggesting that descriptions may introduce additional vocabulary that does not always contribute to recommendation relevance.

- **Experiment 4 – Title + Description + Transcript + Tags:** Including transcripts provided a more comprehensive representation of each TED Talk's content. The recommendations showed stronger contextual relationships in several examples, particularly for education, films and music. However, a few irrelevant recommendations were still observed.

### Final Feature Selection

Based on the observations from all four experiments, **Experiment 4 – Title + Description + Transcript + Tags** was selected as the preferred feature combination for the TED Talks Recommendation System.

The primary reason for this selection is that it incorporates multiple sources of textual information, allowing the recommendation model to consider not only the title and topics but also the descriptions and actual spoken content of each TED Talk.

Although including transcripts increases the amount of textual data and does not guarantee that every recommendation will be relevant, it provides a richer representation of the talks and produced more meaningful contextual recommendations across most of the selected examples.

Therefore, Experiment 4 was considered the most suitable feature combination among the four approaches evaluated and will be used as the preferred feature set for further development of the recommendation system.

**Overall Learning:** The experiments demonstrated that feature selection plays an important role in content-based recommendation systems. Combining different textual features can improve the representation of content and help generate more contextually relevant recommendations than relying on titles alone.

## Task 7: Understanding User Preferences and Preparing Interaction Data 

1. A simulated user interaction dataset was created containing 20 users and 280 interactions across 50 TED Talks.

2. Each user has 14 recorded TED Talk interactions, including ratings, likes, watch status, and bookmarks.

3. The user-item matrix was successfully generated with a shape of 20 × 50.

4. Out of 1,000 possible user-talk combinations, 280 contain ratings, resulting in a matrix density of 28%.

5. The remaining 720 entries represent missing ratings, indicating that users have not rated those TED Talks.

6. The rating analysis identified TED Talks with comparatively higher average ratings and greater interaction counts.

7. Every user has rated 14 TED Talks, while their average ratings differ according to their simulated preferences.

8. The interaction patterns provide a foundation for understanding Collaborative Filtering, including user-based and item-based recommendation approaches.

**Conclusion:** Task 7 successfully demonstrates how user interaction data can be collected, analyzed, and transformed into a user-item matrix. This data can be used as the foundation for implementing Collaborative Filtering in the recommendation system.

**Dataset limitation:** All user profiles, interactions, and ratings are simulated. They are intended for learning and experimentation rather than representing real-world TED user behavior.

## Task 8: Collaborative Filtering Recommendation Model

**Notebook:** `notebooks/08_collaborative_filtering.ipynb`

Implemented a user-based Collaborative Filtering Recommendation Model to generate personalized TED Talk recommendations based on user preferences and rating patterns.

### Activities Performed

1. **Load Interaction Dataset**
   - Loaded the simulated user interaction dataset generated in Task 7 from `data/interaction/user_interactions.csv`.
   - Used the existing interaction records containing user IDs, TED Talk IDs, ratings, and other interaction details.

2. **Create User-Item Matrix**
   - Created a user-item matrix using the Pandas `pivot()` function.
   - Represented users as rows and TED Talk IDs as columns, with ratings as matrix values.
   - Generated a matrix of **20 users × 50 TED Talks**.

3. **Calculate User Similarity**
   - Filled missing ratings with zero for the initial similarity calculation.
   - Applied Cosine Similarity using Scikit-learn to identify users with similar rating patterns.
   - Generated a user similarity matrix of shape **20 × 20**.

4. **Identify Similar Users**
   - Identified the five most similar users for a selected target user based on cosine similarity scores.
   - For example, U003 was identified as the most similar user to U001, with a similarity score of approximately **0.491711**.

5. **Develop a Recommendation Function**
   - Developed a reusable Python function named `recommend_for_user(user_id, top_n=5)`.
   - Identified similar users and TED Talks that the target user had not rated.
   - Calculated predicted ratings using a similarity-weighted average of ratings from similar users.
   - Sorted recommendations in descending order of predicted ratings.

6. **Test the Recommendation Model**
   - Tested the recommendation function using three different users: U001, U006, and U011.
   - Verified that valid users received recommendations successfully.
   - Confirmed that previously rated TED Talks were excluded.
   - Verified that recommendations were sorted by predicted ratings.
   - Tested invalid User ID handling using `ValueError`.
   - All recommendation validation checks passed.

7. **Display TED Talk Titles**
   - Connected recommended TED Talk IDs with the original cleaned dataset, `data/processed/ted_talks_cleaned.csv`.
   - Verified that all interaction TED Talk IDs matched the original dataset.
   - Displayed the final recommendations with TED Talk ID, TED Talk Title, and Predicted Rating.

8. **Analyze and Document Results**
   - Documented how cosine similarity identifies users with similar preferences.
   - Explained how similarity-weighted ratings generate recommendations.
   - Observed personalized recommendation results across different users.
   - Analyzed the influence of user preferences on recommendation results.
   - Documented implementation limitations, including simulated interaction data, limited users and TED Talks, missing ratings, and the cold-start problem.

### Sample Recommendation Results

| User ID | Top Recommended TED Talk | Predicted Rating |
|---|---|---:|
| U001 | Will our kids be a different species? | 5.00 |
| U006 | Don't build your home, grow it! | 5.00 |
| U011 | Dog-friendly dog training | 5.00 |

### Key Observations

- Cosine Similarity successfully identified users with similar rating patterns.
- Similarity-weighted average ratings were used to predict ratings for previously unrated TED Talks.
- Different users received different recommendation lists based on their similarity relationships and neighbours' ratings.
- The model successfully generated the top five recommendations for each tested user.
- The implementation demonstrates the working of a basic user-based collaborative filtering system.

**Limitation:** The interaction dataset contains 280 simulated interactions from 20 users across 50 selected TED Talks. Therefore, the recommendation results demonstrate the collaborative filtering workflow for educational purposes and do not establish real-world recommendation accuracy.

### Task-9: Building a Hybrid Recommendation Model

## Objective

The objective of this task is to develop a Hybrid Recommendation
Model by combining Content-Based Filtering and Collaborative
Filtering.

The model generates personalized TED Talk recommendations by
considering both content similarity and user rating patterns.

Weighted scoring is used to combine the recommendations from
both approaches and produce a final ranked recommendation list.

## Hybrid Recommendation Approach

The hybrid recommendation system combines two recommendation
techniques:

1. Content-Based Filtering:
   Recommends TED Talks based on the content of talks previously
   rated positively by the user.

2. Collaborative Filtering:
   Recommends TED Talks based on the preferences of users with
   similar rating patterns.

Both recommendation lists are merged using an outer join.
Missing normalized scores are assigned zero.

Min-Max Normalization is applied independently to both
recommendation scores.

The final hybrid score is calculated using:

Hybrid Score = (0.5 × Normalized Content Score)
             + (0.5 × Normalized Collaborative Score)

## Results and Observations

The hybrid recommendation model was successfully implemented
and tested using three simulated users: U001, U006, and U011.

Observations:

- The model generated personalized recommendations for all
  three users.
- Both recommendation approaches contributed to the final
  recommendation list.
- The model successfully combined recommendation scores
  using equal weights.
- Duplicate recommendations were merged.
- Previously interacted TED Talks were excluded.
- The final recommendations were sorted by hybrid score.

All validation tests passed successfully.

## Limitations

- The interaction dataset contains only 20 simulated users.
- Only 50 TED Talks are included in the simulated interaction data.
- The interaction data does not represent real user behaviour.
- Collaborative Filtering may face cold-start problems for
  new users.
- Content-Based Filtering depends on the quality of the
  available textual features.
- The hybrid model currently uses fixed recommendation weights
  of 50% for each approach.
- Min-Max normalized scores depend on the candidate
  recommendations generated for each user.
- Recommendations have not been validated using real user
  feedback.

## Conclusion

A Hybrid Recommendation Model was successfully developed by
combining Content-Based Filtering and Collaborative Filtering.

The model uses TF-IDF-based content representations and
user-user similarity to generate recommendations.

Both recommendation approaches are combined using weighted
scoring after independent Min-Max normalization.

The hybrid recommendation function was tested with multiple
simulated users, and all validation tests passed successfully.

This task demonstrates how combining content-based and
collaborative-filtering techniques can provide a unified
personalized TED Talk recommendation system.

## Task-10: Model Evaluation and Optimization

### Selected Model: Hybrid Recommendation System (50:50)

The Hybrid Recommendation Model has been selected as the final recommendation approach for the AI Personalized TED Talks Recommendation System.

**Final Configuration:**
- Content-Based Weight: 0.5 (50%)
- Collaborative Filtering Weight: 0.5 (50%)
- Recommendation Input: User ID
- Final Recommendation Count: Top 5 TED Talks

**Evaluation Summary:**

| Model | Precision@5 | Recall@5 |
|---|---:|---:|
| Content-Based | 0.00 | 0.00 |
| Collaborative Filtering | 0.20 | 1.00 |
| Hybrid (50:50) | 0.20 | 1.00 |

The hybrid model successfully retrieved the relevant held-out TED Talk in the top five recommendations. The weight experiments also produced the same Precision@5 and Recall@5 for all three tested configurations (30:70, 50:50, and 70:30).

**Justification:**

1. The hybrid approach combines the strengths of content-based and collaborative filtering.
2. It can use talk content as well as user interaction patterns.
3. It offers flexibility to adjust recommendation weights.
4. It provides a suitable foundation for future improvements using real user interactions.

**Final Observation:**

The evaluation was performed using a small held-out sample from simulated interaction data. Therefore, the reported metrics demonstrate the evaluation workflow but should not be considered conclusive evidence of real-world recommendation performance.

The selected 50:50 configuration is the project's balanced default and can be further optimized when a larger real-world interaction dataset becomes available.

## Task 11 – Streamlit UI Development and Model Integration

### Objective
Develop a user-facing Streamlit application and integrate the completed recommendation models to allow users to explore TED Talks, submit ratings, and receive personalized recommendations.

### 1. Streamlit Application Setup
- Developed the application using **Streamlit**.
- Created the main application file `app.py`.
- Integrated the previously trained recommendation models using saved model artifacts.
- Used Streamlit caching to load model resources efficiently.

### 2. Home Page Development
Created an introductory home page containing:
- Application title and introduction.
- About the Recommendation System section.
- Overview of Content-Based Filtering, Collaborative Filtering, and Hybrid Recommendation.
- Application feature descriptions.

### 3. TED Talks Exploration
- Loaded the cleaned TED Talks dataset from `data/processed/ted_talks_cleaned.csv`.
- Provided multiple interest categories, including Science, Technology, Education, Arts & Creativity, Health & Psychology, Environment, Business, Psychology, Communication, and Design.
- Implemented interest-based filtering using predefined topic mappings.
- Allowed users to select a TED Talk from the filtered catalogue.
- Displayed relevant information, including:
  - TED Talk title
  - Speaker name
  - Duration
  - Description
  - Link to watch the TED Talk

### 4. User Rating and Feedback Collection
- Implemented a 1–5 rating system for selected TED Talks.
- Allowed users to submit new ratings and update previously submitted ratings.
- Stored visitor ratings temporarily using Streamlit session state.
- Displayed submitted ratings in a table.

**Rating interpretation:**
- 1–2: Negative feedback
- 3: Neutral feedback
- 4–5: Positive feedback

### 5. Personalized Content-Based Recommendations
Integrated the saved Content-Based Filtering model developed in Task 6.

The application generates personalized recommendations using the visitor's submitted ratings.

- Positively rated talks (4–5) are used to identify preferred content.
- Negatively rated talks (1–2) contribute a similarity-based penalty.
- Neutral ratings (3) are ignored when building the preference profile.
- Already rated TED Talks are excluded from the recommendation results.
- The application displays the top five recommendations with titles, speaker names, preference scores, and TED Talk links.

The preference score is a ranking measure based on positive and negative feedback, not a probability.

### 6. Hybrid Recommendation Demo
Integrated the Content-Based Filtering and Collaborative Filtering models developed in Tasks 6 and 8, respectively, using the Hybrid Recommendation model developed in Task 9.

The hybrid demonstration uses **20 pre-generated simulated user profiles** created during Task 7.

The simulated users represent five interest categories:
- U001–U004: Science
- U005–U008: Technology
- U009–U012: Education
- U013–U016: Arts & Creativity
- U017–U020: Health & Psychology

Users can select a simulated profile from the dropdown to explore its hybrid recommendations.

**Hybrid recommendation workflow:**
1. Retrieve the selected simulated user's historical interactions.
2. Generate Content-Based recommendations using positively rated talks.
3. Generate Collaborative Filtering recommendations using similar simulated users.
4. Normalize the scores from both recommendation approaches independently.
5. Combine the normalized scores using equal weights.
6. Display the top five hybrid recommendations.

The hybrid score is calculated as:

\[
Hybrid\ Score = 0.5 \times Normalized\ Content\ Score
+ 0.5 \times Normalized\ CF\ Score
\]

The application displays:
- TED Talk title
- Speaker name
- Content Similarity score
- Collaborative Predicted Rating
- Hybrid Score
- Link to watch the recommended TED Talk

If a talk appears in only one recommendation list, its missing component score is treated as zero after normalization.

**Note:** The hybrid demonstration uses simulated user profiles and is separate from the current visitor's submitted ratings. The visitor's personalized recommendations are generated through the Content-Based Filtering workflow.

### 7. Recommendation Score Explanations
Added explanatory captions to help users understand:
- How content similarity reflects similarity to previously liked talks.
- How collaborative predicted ratings are estimated using similar simulated users.
- How the final hybrid score combines the normalized recommendation scores.

### 8. Input Validation and Error Handling
Implemented basic handling for:
- Missing interest selections.
- No TED Talks matching the selected interests.
- Missing visitor ratings.
- Neutral-only ratings.
- Negative-only ratings without any positive preference.
- Unavailable dataset files.
- Invalid simulated user IDs in recommendation functions.
- Cases where no recommendations are available.

### 9. Application Execution

Activate the Conda environment:

```bash
conda activate venv/
```

Run the Streamlit application:

```bash
python -m streamlit run app.py
```

The application opens locally in the web browser.

### 10. Outcome
Successfully developed and tested the Streamlit-based TED Talks Recommendation Application with the following capabilities:

- Interest-based TED Talk discovery.
- User rating and feedback collection.
- Personalized Content-Based recommendations.
- Collaborative Filtering recommendations for simulated users.
- Hybrid recommendations combining Content-Based and Collaborative Filtering.
- Interactive recommendation results with relevant TED Talk information.

**Limitations:**
- The collaborative and hybrid recommendation demonstration uses a pre-generated dataset of 20 simulated users and 50 TED Talks.
- Visitor ratings are stored temporarily in Streamlit session state and are not permanently saved.
- The current visitor's ratings are used for personalized Content-Based recommendations; they are not directly used by the simulated-user hybrid demonstration.

 

## Task 12 – UI Enhancement, Responsive Design, and Public Deployment

### Objective

Improve the visual presentation, usability, and responsiveness of the Streamlit application and deploy the updated version publicly using Streamlit Community Cloud.

### 1. UI Design and Styling Enhancements

Enhanced the application's interface to provide a cleaner, more structured, and visually consistent user experience.

**Changes implemented:**

- Developed a custom stylesheet using `assets/style.css`.
- Integrated custom CSS into the Streamlit application.
- Implemented a full-width page layout to utilize available screen space.
- Added a visually enhanced hero section with introductory content.
- Developed modern statistics cards to display important project information.
- Created a reusable section-heading component for consistent page structure.
- Improved the appearance of buttons, input fields, cards, and other interface elements.
- Preserved Streamlit's System, Light, and Dark theme switching functionality.

### 2. TED Talk Display and Rating Interface

Improved the presentation of selected TED Talks and recommendation results.

- Developed structured TED Talk detail cards displaying titles, speaker names, durations, and descriptions.
- Added prominent TED Talk viewing links.
- Improved the rating interface with a dedicated rating card.
- Enhanced personalized recommendation cards to display talk information and preference scores.
- Improved Hybrid Recommendation cards to display Content Similarity, Collaborative Predicted Rating, and Hybrid Score.
- Added compact cards for displaying submitted ratings, improving readability on smaller screens.

### 3. Responsive Design Optimization

Optimized the application layout for different screen sizes.

**Responsive improvements include:**

- Adjusted page spacing and horizontal padding for smaller screens.
- Optimized statistics cards for desktop, tablet, and mobile layouts.
- Improved hero-section spacing and content wrapping.
- Ensured section headings and content remain readable on mobile devices.
- Improved TED Talk detail and rating interfaces for smaller screens.
- Replaced the submitted-ratings dataframe display with compact rating cards to keep both talk titles and ratings visible on mobile screens.

**Responsive testing:**

The application was tested using the following viewport widths:

| Layout | Screen Width |
|---|---:|
| Mobile | 390px |
| Tablet | 768px |
| Laptop | 1366px |
| Desktop | 1920px |

The responsive layout was checked for content alignment, text readability, component spacing, and unwanted horizontal scrolling.

### 4. Public Deployment Using Streamlit Community Cloud

Successfully deployed the updated Streamlit application using Streamlit Community Cloud.

**Deployment details:**

- **GitHub Repository:** [TED-TALK-RECOMMENDATION-SYSTEM](https://github.com/springboardmentor098/TED-TALK-RECOMMENDATION-SYSTEM)
- **Development Branch:** `Aman_Gupta`
- **Application Framework:** Streamlit
- **Deployment Platform:** Streamlit Community Cloud
- **Public Application:** [AI Personalized TED Talks Recommendation System](https://ted-talks-personalized-recommender.streamlit.app/)

### 5. Deployment Workflow

The following steps were completed to publish the updated application:

1. Saved and verified all local application changes.
2. Committed and pushed the updated project to the `Aman_Gupta` branch.
3. Updated the forked repository from its upstream repository to synchronize the latest changes.
4. Pushed the synchronized branch using GitHub Desktop.
5. Restarted the existing Streamlit application.
6. Refreshed the public application URL and verified that the latest UI changes were visible.

### 6. Final Outcome

Successfully enhanced and deployed the AI Personalized TED Talks Recommendation System with an improved user interface and responsive layout.

The publicly accessible application provides:

- Interest-based TED Talk discovery.
- Interactive rating submission and session-based rating management.
- Personalized Content-Based recommendations.
- Hybrid Recommendation demonstrations using simulated user profiles.
- Improved TED Talk detail and recommendation cards.
- Responsive layouts for mobile, tablet, and desktop screens.
- System, Light, and Dark theme support.

**Final Application URL:** https://ted-talks-personalized-recommender.streamlit.app/

**Conclusion:** The project has progressed from dataset exploration and recommendation model development to an interactive, responsive, and publicly deployed Streamlit application. The original recommendation algorithms and their model artifacts remain unchanged during the UI enhancement and deployment process.