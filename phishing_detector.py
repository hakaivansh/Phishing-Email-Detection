import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# Load dataset
data = pd.read_csv("phishing_emails.csv")

# Combine subject, sender, and body into one text field
data["text"] = (
    data["subject"] + " " +
    data["sender"] + " " +
    data["body"]
)

# Features and labels
X = data["text"]
y = data["label"]

# Convert text into numerical features
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Predict
predictions = model.predict(X_test)

# Display results
print("\nAccuracy:", accuracy_score(y_test, predictions))

print("\nConfusion Matrix")
print(confusion_matrix(y_test, predictions))

print("\nClassification Report")
print(classification_report(y_test, predictions))

# Test a custom email
email = input("\nEnter an email to test:\n")

email_vector = vectorizer.transform([email])

prediction = model.predict(email_vector)

print("\nPrediction:", prediction[0].upper())