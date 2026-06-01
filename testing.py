import pickle

# Load saved model and vectorizer
model = pickle.load(open("fake_news_model.pkl", "rb"))
tfidf = pickle.load(open("tfidf_vectorizer.pkl", "rb"))

print("=" * 60)
print("FAKE NEWS DETECTION SYSTEM")
print("=" * 60)

while True:

    news_text = input("\nEnter News Text:\n")

    if news_text.strip() == "":
        print("Please enter some text.")
        continue

    # Convert text to TF-IDF features
    news_vector = tfidf.transform([news_text])

    # Predict
    prediction = model.predict(news_vector)[0]

    # Probability score (confidence)
    decision_score = model.decision_function(news_vector)[0]

    print("\nPrediction Result")
    print("-" * 30)

    if prediction == 1:
        print("REAL NEWS")
    else:
        print("FAKE NEWS")

    print(f"Confidence Score: {abs(decision_score):.2f}")

    choice = input("\nDo you want to test another news? (y/n): ")

    if choice.lower() != 'y':
        print("\nThank You!")
        break
