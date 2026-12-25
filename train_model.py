
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report


# Učitavanje dataset-a
df = pd.read_csv("products.csv")

# Čišćenje podataka
df.columns = df.columns.str.strip()

category_mapping = {
    'fridge': 'Fridges',
    'CPU': 'CPUs',
    'Mobile Phone': 'Mobile Phones'
}

df['Category Label'] = df['Category Label'].replace(category_mapping)

df = df.dropna(subset=['Product Title', 'Category Label'])
df = df[df['Product Title'].astype(str).str.strip() != '']

# Priprema podataka
X = df['Product Title']
y = df['Category Label']

# TF-IDF vektorizacija
tfidf = TfidfVectorizer(
    max_features=5000,
    ngram_range=(1, 2),
    stop_words='english'
)

X_tfidf = tfidf.fit_transform(X)

# Podjela na trening i test skup
X_train, X_test, y_train, y_test = train_test_split(
    X_tfidf,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Treniranje modela
model = LogisticRegression(
    max_iter=1000,
    random_state=42
)

model.fit(X_train, y_train)

# Evaluacija modela
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# Čuvanje modela i TF-IDF vektorizatora
final_model = {
    'model': model,
    'tfidf': tfidf
}

joblib.dump(final_model, 'product_category_model.pkl')

print("\nModel saved successfully!")
