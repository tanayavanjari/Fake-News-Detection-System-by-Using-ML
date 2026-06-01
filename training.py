import pandas as pd
import numpy as np
import pickle
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import PassiveAggressiveClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)

# =====================================================
# LOAD DATA
# =====================================================

print("=" * 60)
print("FAKE NEWS DETECTION SYSTEM")
print("=" * 60)

true_df = pd.read_csv("dataset/true.csv")
fake_df = pd.read_csv("dataset/fake.csv", low_memory=False)

# Keep only text column
true_df = true_df[['text']]
fake_df = fake_df[['text']]

# Labels
true_df['label'] = 1
fake_df['label'] = 0

# Merge datasets
df = pd.concat([true_df, fake_df], ignore_index=True)

# Remove missing values
df.dropna(inplace=True)

# Remove duplicate news
df.drop_duplicates(subset=['text'], inplace=True)

print(f"\nTotal Records : {len(df)}")
print(f"True News     : {len(df[df['label']==1])}")
print(f"Fake News     : {len(df[df['label']==0])}")

# =====================================================
# FEATURES AND LABELS
# =====================================================

X = df['text']
y = df['label']

# =====================================================
# TRAIN TEST SPLIT
# =====================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Samples :", len(X_train))
print("Testing Samples  :", len(X_test))

# =====================================================
# TF-IDF VECTORIZATION
# =====================================================

print("\nApplying TF-IDF Vectorization...")

tfidf = TfidfVectorizer(
    stop_words='english',
    max_df=0.7,
    min_df=2,
    ngram_range=(1, 2),
    max_features=50000
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print("Vocabulary Size :", len(tfidf.get_feature_names_out()))

# =====================================================
# MODEL TRAINING
# =====================================================

print("\nTraining Model...")

model = PassiveAggressiveClassifier(
    max_iter=1000,
    random_state=42
)

model.fit(X_train_tfidf, y_train)

# =====================================================
# PREDICTIONS
# =====================================================

y_pred = model.predict(X_test_tfidf)

# =====================================================
# EVALUATION
# =====================================================

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\n" + "=" * 60)
print("MODEL RESULTS")
print("=" * 60)

print(f"Accuracy  : {accuracy*100:.2f}%")
print(f"Precision : {precision*100:.2f}%")
print(f"Recall    : {recall*100:.2f}%")
print(f"F1 Score  : {f1*100:.2f}%")

print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# =====================================================
# SAVE MODEL
# =====================================================

pickle.dump(model, open("fake_news_model.pkl", "wb"))
pickle.dump(tfidf, open("tfidf_vectorizer.pkl", "wb"))

print("\nModel Saved Successfully")

# =====================================================
# GRAPH 1 : CONFUSION MATRIX
# =====================================================

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(7, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    xticklabels=['Fake', 'True'],
    yticklabels=['Fake', 'True']
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.tight_layout()
plt.savefig("confusion_matrix.png")
plt.close()

# =====================================================
# GRAPH 2 : CLASS DISTRIBUTION
# =====================================================

plt.figure(figsize=(6, 5))

counts = df['label'].value_counts()

plt.bar(
    ['Fake News', 'True News'],
    [counts[0], counts[1]]
)

plt.title("Dataset Distribution")
plt.ylabel("Number of Samples")

plt.tight_layout()
plt.savefig("class_distribution.png")
plt.close()

# =====================================================
# GRAPH 3 : PERFORMANCE METRICS
# =====================================================

metrics_names = [
    'Accuracy',
    'Precision',
    'Recall',
    'F1 Score'
]

metrics_values = [
    accuracy * 100,
    precision * 100,
    recall * 100,
    f1 * 100
]

plt.figure(figsize=(8, 5))

bars = plt.bar(
    metrics_names,
    metrics_values
)

for bar in bars:
    plt.text(
        bar.get_x() + bar.get_width()/2,
        bar.get_height(),
        f"{bar.get_height():.2f}",
        ha='center'
    )

plt.ylim(0, 100)
plt.ylabel("Percentage")
plt.title("Performance Metrics")

plt.tight_layout()
plt.savefig("performance_metrics.png")
plt.close()

# =====================================================
# GRAPH 4 : TOP IMPORTANT WORDS
# =====================================================

feature_names = tfidf.get_feature_names_out()

coef = model.coef_[0]

top_positive_indices = coef.argsort()[-20:]

top_words = feature_names[top_positive_indices]
top_scores = coef[top_positive_indices]

plt.figure(figsize=(10, 8))

plt.barh(top_words, top_scores)

plt.title("Top 20 Important Words")

plt.tight_layout()
plt.savefig("important_words.png")
plt.close()

# =====================================================
# GRAPH 5 : PIE CHART
# =====================================================

plt.figure(figsize=(6, 6))

plt.pie(
    [counts[0], counts[1]],
    labels=['Fake', 'True'],
    autopct='%1.1f%%'
)

plt.title("Fake vs True News Distribution")

plt.savefig("dataset_pie_chart.png")
plt.close()

# =====================================================
# SAVE RESULTS
# =====================================================

results = pd.DataFrame({
    "Metric": ["Accuracy", "Precision", "Recall", "F1 Score"],
    "Value": [
        accuracy * 100,
        precision * 100,
        recall * 100,
        f1 * 100
    ]
})

results.to_csv("model_results.csv", index=False)

print("\nGenerated Files:")
print("- fake_news_model.pkl")
print("- tfidf_vectorizer.pkl")
print("- confusion_matrix.png")
print("- class_distribution.png")
print("- performance_metrics.png")
print("- important_words.png")
print("- dataset_pie_chart.png")
print("- model_results.csv")

print("\nTraining Completed Successfully!")
