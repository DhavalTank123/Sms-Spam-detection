import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# -----------------------------
# 1. Load Dataset
# -----------------------------
data = pd.read_csv("spam.csv", encoding='latin-1')

# Keep required columns
data = data[['v1', 'v2']]
data.columns = ['label', 'message']

# Convert labels to binary
data['label'] = data['label'].map({'ham': 0, 'spam': 1})

# -----------------------------
# 2. Train-Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    data['message'], data['label'], test_size=0.2, random_state=42
)

# -----------------------------
# 3. Text Vectorization (TF-IDF)
# -----------------------------
vectorizer = TfidfVectorizer()
X_train = vectorizer.fit_transform(X_train)
X_test = vectorizer.transform(X_test)

# -----------------------------
# 4. Train Model (Naive Bayes)
# -----------------------------
model = MultinomialNB()
model.fit(X_train, y_train)

# -----------------------------
# 5. Predict & Evaluate
# -----------------------------
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))

# -----------------------------
# 6. Confusion Matrix Plot
# -----------------------------
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# -----------------------------
# 7. Prediction Distribution Plot
# -----------------------------
unique, counts = np.unique(y_pred, return_counts=True)

plt.figure()
plt.bar(["Ham", "Spam"], counts)
plt.title("Prediction Distribution")
plt.xlabel("Class")
plt.ylabel("Count")
plt.show()

# -----------------------------
# 8. Manual Test Function
# -----------------------------
def predict_spam(text):
    text_vector = vectorizer.transform([text])
    prediction = model.predict(text_vector)[0]
    
    result = "Spam ❌" if prediction == 1 else "Not Spam ✅"
    print("Message:", text)
    print("Prediction:", result)

# Example manual tests
predict_spam("WINNER!! As a valued network customer you have been selected to receivea �900 prize reward! To claim call 09061701461. Claim code KL341. Valid 12 hours only")
predict_spam("Hey, are we meeting tomorrow?")
