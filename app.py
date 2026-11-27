import re
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.set_page_config(
    page_title="Netflix Content Classifier",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Netflix Content Classification")
st.caption("Machine learning app to classify a Netflix title as a Movie or TV Show.")

st.info(
    "Upload the Netflix Titles CSV used in the notebook. "
    "The app prepares the metadata, trains the Random Forest pipeline, "
    "and then predicts the content type for a new title."
)

@st.cache_data
def load_and_prepare_data(file_bytes):
    from io import BytesIO

    raw = pd.read_csv(BytesIO(file_bytes))

    required = {
        "type", "country", "release_year", "rating",
        "duration", "listed_in"
    }
    missing = required.difference(raw.columns)
    if missing:
        raise ValueError(
            "CSV is missing required columns: " + ", ".join(sorted(missing))
        )

    data = raw.copy()

    # Convert duration strings such as "90 min", "1 Season", "2 Seasons".
    duration_text = data["duration"].fillna("").astype(str)
    data["duration_type"] = np.where(
        duration_text.str.contains("Season", case=False, na=False),
        "Seasons",
        "Minutes"
    )
    data["duration_value"] = pd.to_numeric(
        duration_text.str.extract(r"(\d+(?:\.\d+)?)", expand=False),
        errors="coerce"
    )

    # Keep the target and the six metadata features used in the notebook.
    feature_columns = [
        "country", "release_year", "rating",
        "listed_in", "duration_value", "duration_type"
    ]
    model_data = data[["type"] + feature_columns].copy()
    model_data = model_data[model_data["type"].isin(["Movie", "TV Show"])]
    model_data = model_data.dropna(subset=["type"])

    return raw, model_data, feature_columns


def build_model():
    numerical_features = ["release_year", "duration_value"]
    categorical_features = ["country", "rating", "listed_in", "duration_type"]

    numerical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer(transformers=[
        ("numerical", numerical_transformer, numerical_features),
        ("categorical", categorical_transformer, categorical_features)
    ])

    return Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=200,
            max_depth=15,
            random_state=42,
            n_jobs=-1
        ))
    ])


with st.sidebar:
    st.header("📁 Dataset")
    uploaded_file = st.file_uploader(
        "Upload netflix_titles.csv",
        type=["csv"]
    )
    st.caption("Expected dataset: Netflix Titles Dataset")

if uploaded_file is None:
    st.markdown("### Get started")
    st.write("Upload `netflix_titles.csv` in the sidebar to train the classifier.")
    st.markdown(
        """
        **Model workflow**
        1. Load and inspect Netflix metadata
        2. Extract duration value and duration type
        3. Impute missing values and encode categorical features
        4. Train a Random Forest classifier
        5. Evaluate the model and classify a new title
        """
    )
    st.stop()

try:
    raw_df, model_df, feature_columns = load_and_prepare_data(
        uploaded_file.getvalue()
    )
except Exception as exc:
    st.error(f"Could not load the dataset: {exc}")
    st.stop()

if model_df.empty:
    st.error("No rows with target labels Movie or TV Show were found.")
    st.stop()

X = model_df[feature_columns]
y = model_df["type"]

if y.nunique() < 2:
    st.error("The dataset must contain both Movie and TV Show examples.")
    st.stop()

# Use stratification when each class has enough rows.
class_counts = y.value_counts()
stratify_target = y if class_counts.min() >= 2 else None

try:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.20,
        random_state=42,
        stratify=stratify_target
    )

    model = build_model()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
except Exception as exc:
    st.error(f"Model training failed: {exc}")
    st.stop()

accuracy = accuracy_score(y_test, y_pred)

st.subheader("Dataset overview")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Original rows", f"{len(raw_df):,}")
c2.metric("Usable rows", f"{len(model_df):,}")
c3.metric("Features", len(feature_columns))
c4.metric("Test accuracy", f"{accuracy:.2%}")

left, right = st.columns(2)
with left:
    st.markdown("**Content type distribution**")
    counts = model_df["type"].value_counts()
    fig, ax = plt.subplots()
    counts.reindex(["Movie", "TV Show"]).dropna().plot(
        kind="bar", ax=ax
    )
    ax.set_xlabel("Content type")
    ax.set_ylabel("Number of titles")
    ax.tick_params(axis="x", rotation=0)
    st.pyplot(fig)
    plt.close(fig)

with right:
    st.markdown("**Missing values in model features**")
    missing = model_df[feature_columns].isna().sum().sort_values(ascending=False)
    missing = missing[missing > 0]
    if missing.empty:
        st.success("No missing values in the selected features.")
    else:
        st.dataframe(
            missing.rename("Missing values").to_frame(),
            use_container_width=True
        )

with st.expander("Preview prepared data"):
    st.dataframe(model_df.head(20), use_container_width=True)

st.subheader("Model evaluation")
st.write(f"Random Forest test accuracy: **{accuracy:.2%}**")

report = classification_report(
    y_test, y_pred, output_dict=True, zero_division=0
)
report_df = pd.DataFrame(report).transpose()
st.dataframe(report_df.round(3), use_container_width=True)

labels = ["Movie", "TV Show"]
cm = confusion_matrix(y_test, y_pred, labels=labels)
fig, ax = plt.subplots()
image = ax.imshow(cm)
ax.set(
    xticks=range(len(labels)),
    yticks=range(len(labels)),
    xticklabels=labels,
    yticklabels=labels,
    xlabel="Predicted label",
    ylabel="Actual label",
    title="Confusion matrix"
)
for i in range(len(labels)):
    for j in range(len(labels)):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center")
fig.colorbar(image, ax=ax)
st.pyplot(fig)
plt.close(fig)

st.subheader("🔮 Predict a new Netflix title")
st.write("Enter the title metadata below. The title name itself is not used by this model.")

country_options = sorted(
    model_df["country"].dropna().astype(str).unique().tolist()
)
rating_options = sorted(
    model_df["rating"].dropna().astype(str).unique().tolist()
)
genre_options = sorted(
    model_df["listed_in"].dropna().astype(str).unique().tolist()
)

with st.form("prediction_form"):
    col1, col2 = st.columns(2)

    with col1:
        country = st.selectbox(
            "Country",
            options=country_options,
            index=country_options.index("India") if "India" in country_options else 0
        )
        release_year = st.number_input(
            "Release year", min_value=1900, max_value=2100,
            value=2024, step=1
        )
        rating = st.selectbox(
            "Content rating",
            options=rating_options,
            index=rating_options.index("TV-MA") if "TV-MA" in rating_options else 0
        )

    with col2:
        listed_in = st.selectbox(
            "Genre / listed-in category",
            options=genre_options,
            index=0
        )
        duration_type = st.selectbox(
            "Duration type", ["Minutes", "Seasons"]
        )
        duration_value = st.number_input(
            "Duration value",
            min_value=1,
            max_value=1000,
            value=2 if duration_type == "Seasons" else 90,
            step=1
        )

    submitted = st.form_submit_button(
        "Predict content type",
        type="primary",
        use_container_width=True
    )

if submitted:
    new_title = pd.DataFrame([{
        "country": country,
        "release_year": int(release_year),
        "rating": rating,
        "listed_in": listed_in,
        "duration_value": float(duration_value),
        "duration_type": duration_type
    }])

    prediction = model.predict(new_title)[0]
    probabilities = model.predict_proba(new_title)[0]
    class_names = model.named_steps["classifier"].classes_
    probability_map = dict(zip(class_names, probabilities))
    confidence = probability_map[prediction]

    if prediction == "Movie":
        st.success(f"Predicted content type: **{prediction}**")
    else:
        st.success(f"Predicted content type: **{prediction}**")

    st.metric("Model confidence", f"{confidence:.1%}")
    probability_df = pd.DataFrame({
        "Content type": class_names,
        "Probability": probabilities
    }).set_index("Content type")
    st.bar_chart(probability_df)

st.caption(
    "Note: This is a metadata-based educational classifier. "
    "Its prediction reflects patterns in the uploaded dataset and is not an official Netflix classification."
)
