from pathlib import Path
import html
import re

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image
from skimage.color import rgb2gray
from skimage.feature import hog
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


BASE_DIR = Path(__file__).resolve().parent
CAR_MODEL_PATH = BASE_DIR / "numbers" / "models" / "car_price_model.joblib"
CAR_DATA_PATH = BASE_DIR / "numbers" / "data" / "train.csv"
SPAM_MODEL_PATH = BASE_DIR / "Text" / "models" / "ML model.joblib"
SPAM_DATA_PATH = BASE_DIR / "Text" / "data" / "spam.csv"
IMAGE_MODEL_DIR = BASE_DIR / "Model Image" / "models"

st.set_page_config(page_title="Machine Learning Project", page_icon="🤖", layout="centered")
st.title("Machine Learning Models")
st.write("Choose a project from the menu and enter the information to get a prediction.")


@st.cache_resource
def load_car_model():
    artifact = joblib.load(CAR_MODEL_PATH)
    if isinstance(artifact, dict):
        return artifact["model"]
    return artifact


@st.cache_data
def load_car_options():
    data = pd.read_csv(CAR_DATA_PATH)
    return {
        "manufacturers": sorted(data["Manufacturer"].dropna().astype(str).unique()),
        "max_year": int(data["Prod. year"].max()),
        "min_year": int(data["Prod. year"].min()),
    }


def clean_message(message):
    message = str(message)
    message = html.unescape(message)
    message = re.sub(r"<.*?>", " ", message)
    message = re.sub(r"http\S+|www\S+|https\S+", "", message)
    message = message.lower()
    message = re.sub(r"\d+", " ", message)
    message = re.sub(r"[^a-z\s]", " ", message)
    words = message.split()
    return " ".join(
        word for word in words
        if word not in ENGLISH_STOP_WORDS or word in ["not", "nor", "no"]
    )


@st.cache_resource
def load_spam_model_and_vectorizer():
    artifact = joblib.load(SPAM_MODEL_PATH)
    model = artifact["model"]

    data = pd.read_csv(SPAM_DATA_PATH, encoding="latin-1")
    extra_columns = ["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"]
    for column in extra_columns:
        if column not in data.columns:
            data[column] = ""

    data["v2"] += (
        data["Unnamed: 2"].fillna("")
        + data["Unnamed: 3"].fillna("")
        + data["Unnamed: 4"].fillna("")
    )
    data.drop(columns=extra_columns, inplace=True)
    data.drop_duplicates(inplace=True)
    data["v2"] = data["v2"].apply(clean_message)
    data["v1"] = LabelEncoder().fit_transform(data["v1"])

    x_train, _, _, _ = train_test_split(
        data["v2"],
        data["v1"],
        test_size=0.3,
        random_state=42,
    )

    vectorizer = TfidfVectorizer(
        max_features=6000,
        ngram_range=(1, 2),
        max_df=0.85,
        min_df=1,
    )
    vectorizer.fit(x_train)
    return model, vectorizer, artifact.get("model_name", "Spam classifier")


@st.cache_resource
def load_image_model(model_name):
    model_file = IMAGE_MODEL_DIR / f"{model_name}.joblib"
    return joblib.load(model_file)


@st.cache_resource
def load_image_preprocessing():
    pca_path = IMAGE_MODEL_DIR / "PCA.joblib"
    classes_path = IMAGE_MODEL_DIR / "classes.joblib"

    if not pca_path.exists() or not classes_path.exists():
        return None, None

    return joblib.load(pca_path), joblib.load(classes_path)


def extract_uploaded_image_features(uploaded_image, pca):
    image = Image.open(uploaded_image).convert("RGB")
    image = image.resize((224, 224), Image.Resampling.BILINEAR)
    image_array = np.asarray(image, dtype=np.float32) / 255.0

    raw_pixels = image_array.reshape(1, -1)
    pca_features = pca.transform(raw_pixels)

    gray_image = rgb2gray(image_array)
    hog_features = hog(
        gray_image,
        orientations=15,
        pixels_per_cell=(48, 48),
        cells_per_block=(2, 2),
        block_norm="L2-Hys",
    ).reshape(1, -1)

    color_histogram = []
    for channel in range(3):
        histogram, _ = np.histogram(
            image_array[:, :, channel],
            bins=64,
            range=(0, 1),
        )
        color_histogram.extend(histogram / histogram.sum())

    color_histogram = np.asarray(color_histogram, dtype=np.float32).reshape(1, -1)
    return np.hstack([pca_features, color_histogram, hog_features])


def show_car_price_page():
    st.header("Car Price Prediction")
    st.write("Enter the car details below.")

    try:
        model = load_car_model()
        options = load_car_options()
    except Exception as error:
        st.error(f"Could not load the car model: {error}")
        st.info("Install the packages in requirements.txt and try again.")
        return

    with st.form("car_form"):
        col1, col2 = st.columns(2)

        with col1:
            manufacturer = st.selectbox("Manufacturer", options["manufacturers"])
            car_model = st.text_input("Model", value="Corolla")
            year = st.number_input(
                "Production year",
                min_value=options["min_year"],
                max_value=options["max_year"],
                value=min(2018, options["max_year"]),
                step=1,
            )
            category = st.selectbox(
                "Category",
                ["Sedan", "Jeep", "Hatchback", "Minivan", "Coupe", "Universal", "Microbus", "Goods wagon", "Pickup", "Cabriolet", "Limousine"],
            )
            fuel_type = st.selectbox(
                "Fuel type",
                ["Petrol", "Diesel", "Hybrid", "LPG", "CNG", "Plug-in Hybrid", "Hydrogen"],
            )
            engine_volume = st.number_input("Engine volume", min_value=0.5, max_value=8.0, value=2.0, step=0.1)
            turbo = st.checkbox("Turbo engine")
            cylinders = st.selectbox("Cylinders", [1, 2, 3, 4, 5, 6, 8, 10, 12, 16], index=3)
            mileage = st.number_input("Mileage (km)", min_value=0, max_value=2_000_000, value=100_000, step=1_000)

        with col2:
            levy_unknown = st.checkbox("Levy is not available", value=False)
            levy = st.number_input(
                "Levy",
                min_value=0,
                max_value=100_000,
                value=0,
                step=10,
                disabled=levy_unknown,
            )
            leather = st.selectbox("Leather interior", ["Yes", "No"])
            gearbox = st.selectbox("Gear box type", ["Automatic", "Tiptronic", "Manual", "Variator"])
            drive_wheels = st.selectbox("Drive wheels", ["Front", "4x4", "Rear"])
            doors_label = st.selectbox("Doors", ["4–5 doors", "2–3 doors", "More than 5 doors"])
            wheel = st.selectbox("Steering wheel", ["Left wheel", "Right-hand drive"])
            color = st.selectbox(
                "Color",
                ["Black", "White", "Silver", "Grey", "Blue", "Red", "Green", "Orange", "Brown", "Carnelian red", "Golden", "Beige", "Sky blue", "Yellow", "Purple", "Pink"],
            )
            airbags = st.selectbox("Airbags", [0, 2, 4, 6, 8, 10, 12, 14, 16], index=6)

        submitted = st.form_submit_button("Predict car price", use_container_width=True)

    if submitted:
        doors = {"2–3 doors": 2, "4–5 doors": 4, "More than 5 doors": 5}[doors_label]
        input_data = pd.DataFrame([{
            "Levy": np.nan if levy_unknown else float(levy),
            "Manufacturer": manufacturer,
            "Model": car_model.strip() or "Unknown",
            "Category": category,
            "Leather interior": leather,
            "Fuel type": fuel_type,
            "Engine volume": float(engine_volume),
            "Mileage": float(mileage),
            "Cylinders": float(cylinders),
            "Gear box type": gearbox,
            "Drive wheels": drive_wheels,
            "Doors": doors,
            "Wheel": wheel,
            "Color": color,
            "Airbags": int(airbags),
            "Levy_missing": int(levy_unknown),
            "Turbo": int(turbo),
            "Car_age": options["max_year"] - int(year),
        }])

        try:
            prediction = float(model.predict(input_data)[0])
            st.metric("Estimated car price", f"{prediction:,.0f}")
            st.caption("The result uses the same price unit as the training dataset.")
        except Exception as error:
            st.error(f"Prediction failed: {error}")


def show_spam_page():
    st.header("Spam Message Detection")
    st.write("Paste a message to check whether it is spam or not.")

    message = st.text_area("Message", height=150, placeholder="Type or paste a message here...")

    if st.button("Check message", type="primary", use_container_width=True):
        if not message.strip():
            st.warning("Please enter a message first.")
            return

        try:
            model, vectorizer, model_name = load_spam_model_and_vectorizer()
            cleaned_message = clean_message(message)
            message_features = vectorizer.transform([cleaned_message])
            prediction = int(model.predict(message_features)[0])

            st.subheader("Result")
            if prediction == 1:
                st.error("This message is likely SPAM.")
            else:
                st.success("This message is likely NOT SPAM (Ham).")
            st.caption(f"Model: {model_name}")
        except Exception as error:
            st.error(f"Could not check the message: {error}")


def show_flower_page():
    st.header("Flower Classification")
    st.write("Upload a flower image and choose one of the saved models.")

    model_name = st.selectbox(
        "Model",
        ["Logistic Regression", "KNN", "K-Means"],
    )
    uploaded_image = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

    try:
        model = load_image_model(model_name)
    except Exception as error:
        st.error(f"Could not load {model_name}: {error}")
        return

    pca, class_names = load_image_preprocessing()
    if pca is None or class_names is None:
        st.warning(
            "The flower preprocessing files are missing. The saved image models need the PCA transformer, "
            "and K-Means also needs its scaler and class mapping. Run the Image project notebook again "
            "from the beginning; its updated save step will create these files."
        )
        return

    if uploaded_image is not None:
        st.image(uploaded_image, caption="Uploaded image", use_container_width=True)

    if st.button("Classify flower", type="primary", use_container_width=True):
        if uploaded_image is None:
            st.warning("Please upload an image first.")
            return

        try:
            features = extract_uploaded_image_features(uploaded_image, pca)
            if model_name == "K-Means":
                if not isinstance(model, dict) or "scaler" not in model or "cluster_mapping" not in model:
                    st.error("The K-Means file does not contain its scaler and class mapping yet. Run the updated notebook save step.")
                    return
                scaled_features = model["scaler"].transform(features)
                cluster = int(model["model"].predict(scaled_features)[0])
                prediction = model["cluster_mapping"][cluster]
            else:
                expected_features = getattr(model, "n_features_in_", None)
                if expected_features is not None and features.shape[1] != expected_features:
                    st.error(
                        f"This saved model expects {expected_features} features, but the current image extractor "
                        f"creates {features.shape[1]}. Re-run the notebook to retrain and save matching models."
                    )
                    return
                class_id = int(model.predict(features)[0])
                prediction = class_names.get(class_id, str(class_id))

            st.success(f"Predicted flower: {prediction}")
        except Exception as error:
            st.error(f"Could not classify the image: {error}")


with st.sidebar:
    st.title("Menu")
    page = st.radio(
        "Choose a model",
        ["Car Price", "Spam Detection", "Flower Classification"],
    )

if page == "Car Price":
    show_car_price_page()
elif page == "Spam Detection":
    show_spam_page()
else:
    show_flower_page()
