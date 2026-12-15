# Machine Learning Project

<<<<<<< HEAD
This project contains three simple Streamlit pages:

- Car Price Prediction
- Spam Message Detection
- Flower Classification

## Installation

Open a terminal in the project folder and run:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For Command Prompt, activate the environment with `.venv\Scripts\activate.bat`.

## Run the GUI

```bash
streamlit run app.py
```

Streamlit will open the application in your browser.

## Flower Models

The current flower model files do not include all the preprocessing files needed for image prediction. The image notebook now saves the PCA transformer, the K-Means scaler, and the flower class mapping.

To prepare the flower models, install the notebook packages first:

```bash
pip install -r requirements-notebook.txt
```

Then:

1. Open `Model Image/image_problem.ipynb`.
2. Run the notebook cells from the beginning so the dataset is downloaded and the models are trained.
3. Run the final model-saving cell.
4. Start the Streamlit app again.

The car-price and spam pages can use their existing saved models. The spam page rebuilds the TF-IDF vectorizer using the included training data and the same preprocessing used by the project.
=======
## Install requirements
pip install -r requirements.txt

## Run the notebooks

From the repository root:

Part A (car prices): open `numbers/car_price_prediction.ipynb` in Jupyter and run all cells.
Part B (flower images): open `Model Image/image_problem.ipynb` and run all cells (downloads the dataset from Kaggle on first run).
Part C (SMS spam): `python Text/ML2.py`


## Run GUI
streamlit run app.py
>>>>>>> f28f9cc90529bca84d44900314c69d866ccf1b8d
