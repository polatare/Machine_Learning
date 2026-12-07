#______________________{1. Import Libraries}______________________
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import re
import html
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score,confusion_matrix,f1_score,recall_score,precision_score,ConfusionMatrixDisplay,classification_report
from sklearn.base import clone
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from joblib import dump
# ______________________{2. Load the Data}______________________

df = pd.read_csv(Path(__file__).parent / "data" / "spam.csv", encoding="latin-1")
print("Head of the data:\n", df.head(10))
print("Shape of the data:\n", df.shape)
print("Information of the data:\n")
df.info()
print("Description of the data:\n", df.describe(include="all"))
print("Columns of the data:\n", df.columns)

# ______________________{3. Drop 3 columns}______________________

Unnecc_columns = ["Unnamed: 2", "Unnamed: 3", "Unnamed: 4"]
df['v2']+=df['Unnamed: 2'].fillna('') + df['Unnamed: 3'].fillna('') + df['Unnamed: 4'].fillna('')
df.drop(Unnecc_columns, axis = 1, inplace = True)
print("Columns of the data:\n", df.columns)

# ______________________{4. Check missing value}______________________

missing = df.isnull().sum()
print("Missing values:\n", missing)

# ______________________{5. Check Duplicated value}______________________

duplicated = df.duplicated().sum()
print("duplicated values:\n", duplicated)

df.drop_duplicates(inplace=True)
duplicated = df.duplicated().sum()
print("duplicated values:\n", duplicated)

# ______________________{6. frequence of spam/ notspam}______________________

print("Target distribution:\n", df["v1"].value_counts())

sns.countplot(data=df, x="v1")
plt.title("(:Ham vs Spam:)")
plt.xlabel("Type of Message:)")
plt.ylabel("Count")
plt.show()

# ______________________{7. Clean the text}______________________
stop_words = ENGLISH_STOP_WORDS

def cleaning(text):
    text = str(text)
    text = html.unescape(text)
    text = re.sub(r"<.*?>", " ", text)
    text = re.sub(r"http\S+|www\S+|https\S+", '', text)
    text = text.lower()
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-z\s]", " ", text)
    list_text = text.split()
    cleaned_text = ''

    for voc in list_text:
        # no in stopwords or equl not nor no
        if voc not in stop_words or voc in ['not', 'nor', 'no']:
            cleaned_text += voc + ' ' 
    return cleaned_text.strip()

# ______________________{8. print clean data}______________________

print("message before cleaning:\n", df['v2'][0])

df['v2'] = df['v2'].apply(cleaning)

print("message after cleaning:\n", df['v2'][0])

# _____________________{9.1 encoding the target variable}______________________________
# note that 1 is for spam and 0 is for ham and 1 is the positive class 
encoder = LabelEncoder()
df['v1'] = encoder.fit_transform(df['v1'])
print("*"*50)
print("Target variable after encoding:\n", df['v1'].value_counts())
print(df['v1'][0:10])
# _____________________{9.2 Split the x and y ( 70% / 15% / 15%)}______________________

X = df['v2'] 
y = df['v1'] 
x_train, x_valid, y_train, y_valid = train_test_split(X, y, test_size=0.3, random_state=42)
x_valid, x_test, y_valid, y_test = train_test_split(x_valid, y_valid, train_size=0.5, random_state=42)

print("Shape of x_train:\n", x_train.shape)
print("Shape of x_valid:\n", x_valid.shape)
print("Shape of x_test:\n", x_test.shape)
# _____________________{10. Vectorization}______________________
vectorizer = TfidfVectorizer(
    max_features=6000,
    ngram_range=(1, 2),
    max_df=0.85,
    min_df=1
)
x_train_vectorized = vectorizer.fit_transform(x_train)
x_test_vectorized = vectorizer.transform(x_test)
x_valid_vectorized = vectorizer.transform(x_valid)
print("="*50)
print("Shape of x_train_vectorized:\n", x_train_vectorized.shape)
print("Shape of x_test_vectorized:\n", x_test_vectorized.shape)
print("Shape of x_valid_vectorized:\n", x_valid_vectorized.shape)
print("="*50)
print(x_train_vectorized[0])
# _____________________{11. model training}______________________
models={
    "Logistic Regression": LogisticRegression(
        random_state=42,
        max_iter=1000
    ),
    "Linear SVM": SVC(
        random_state=42,
        kernel='linear'
    )
}

c = [0.01, 0.1, 1, 10]
results = {}
Trained_models = {}
for name, model in models.items():
    for i in c:
        cur_model = clone(model)
        cur_model.set_params(C=i)

        cur_model.fit(x_train_vectorized, y_train)
        y_train_pred = cur_model.predict(x_train_vectorized)
        y_valid_pred = cur_model.predict(x_valid_vectorized)

        train_accuracy = accuracy_score(y_train, y_train_pred)
        valid_accuracy = accuracy_score(y_valid, y_valid_pred)
        results[(name, i)] = {
            "train_accuracy": train_accuracy,
            "valid_accuracy": valid_accuracy,
            "gap": train_accuracy - valid_accuracy
        }
        Trained_models[(name, i)] = cur_model

results_df = pd.DataFrame(results).T
result_df_sort =  results_df.sort_values(by='valid_accuracy', ascending=False)
print("Results:\n", result_df_sort)
print("Trained Models:\n", Trained_models)

# _____________________{12. use the best model}_________________________
best_model = result_df_sort.iloc[0]
name, c_value = best_model.name
print(f"Best Model: {name} with C={c_value}")
best_trained_model = Trained_models[(name, c_value)]
#______________________{13. test the best model}_______________________________
y_test_pred = best_trained_model.predict(x_test_vectorized)
test_accuracy = accuracy_score(y_test, y_test_pred)
print(f"Test Accuracy: {test_accuracy}")
# ______________________{14. create a confusion matrix}____________________
cm = confusion_matrix(y_test, y_test_pred)
p = precision_score(y_test, y_test_pred)
r = recall_score(y_test, y_test_pred)
f1 = f1_score(y_test, y_test_pred)
print(f"Confusion Matrix:\n{cm}")
print(f"Precision: {p}")
print(f"Recall: {r}")
print(f"F1 Score: {f1}")
disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=['ham', 'spam']
)
print("="*50)
print("Classification Report:")
print(classification_report(
    y_test,
    y_test_pred,
    target_names=['ham', 'spam']
))
disp.plot(cmap='Blues')
plt.title('Confusion Matrix')
plt.show()
# ______________________{15. save the best model}______________________
model_path = Path(__file__).parent / "models"
model_path.mkdir(exist_ok=True)
dump(
    {
        "model": best_trained_model,
        "model_name": name
    },
    model_path / "ML model.joblib"
)