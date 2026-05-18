"""
FAQ Chatbot using TF-IDF and Cosine Similarity
Author: Vishakha
Description: A retrieval-based chatbot that finds the most relevant answer
             to a user's question from a predefined FAQ dataset.
"""

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import re

# ─────────────────────────────────────────────
# 1. FAQ Dataset
# ─────────────────────────────────────────────
faq_data = {
    "question": [
        "What is artificial intelligence?",
        "What is machine learning?",
        "What is deep learning?",
        "What is natural language processing?",
        "What is a neural network?",
        "What is supervised learning?",
        "What is unsupervised learning?",
        "What is overfitting in machine learning?",
        "What is a decision tree?",
        "What is random forest?",
        "What is TF-IDF?",
        "What is cosine similarity?",
        "What is a chatbot?",
        "What is Python used for in AI?",
        "What is the difference between AI and ML?",
        "What is data preprocessing?",
        "What is feature engineering?",
        "What is a confusion matrix?",
        "What is precision and recall?",
        "What is cross validation?",
    ],
    "answer": [
        "Artificial Intelligence (AI) is the simulation of human intelligence in machines that are programmed to think, learn, and solve problems like humans.",
        "Machine Learning is a subset of AI where machines learn from data and improve their performance over time without being explicitly programmed.",
        "Deep Learning is a subset of machine learning that uses neural networks with many layers to learn patterns from large amounts of data.",
        "Natural Language Processing (NLP) is a branch of AI that helps computers understand, interpret, and generate human language.",
        "A neural network is a computing system inspired by the human brain, consisting of interconnected nodes (neurons) that process information in layers.",
        "Supervised learning is a type of ML where the model is trained on labeled data — meaning each input has a corresponding correct output.",
        "Unsupervised learning is a type of ML where the model finds hidden patterns in data without any labeled examples.",
        "Overfitting occurs when a model learns the training data too well, including its noise, and performs poorly on new unseen data.",
        "A decision tree is a flowchart-like model that makes decisions by splitting data based on feature values at each node.",
        "Random Forest is an ensemble learning method that builds multiple decision trees and combines their outputs for better accuracy.",
        "TF-IDF (Term Frequency-Inverse Document Frequency) is a technique to measure how important a word is in a document relative to a collection of documents.",
        "Cosine Similarity measures the cosine of the angle between two vectors, used to determine how similar two documents or sentences are.",
        "A chatbot is a software application designed to simulate conversation with humans, especially over the internet.",
        "Python is widely used in AI for data manipulation, model building, and NLP tasks using libraries like Pandas, NumPy, Scikit-learn, and NLTK.",
        "AI is the broad concept of machines being smart, while ML is a specific technique where machines learn from data to achieve AI.",
        "Data preprocessing is the process of cleaning and transforming raw data into a usable format — handling missing values, duplicates, and scaling.",
        "Feature engineering is the process of selecting and transforming raw variables into meaningful features that improve model performance.",
        "A confusion matrix is a table used to evaluate a classification model by showing correct and incorrect predictions for each class.",
        "Precision measures how many predicted positives are actually positive. Recall measures how many actual positives were correctly identified.",
        "Cross validation is a technique to evaluate a model by splitting data into multiple folds and training/testing on different subsets each time.",
    ]
}

df = pd.DataFrame(faq_data)

# ─────────────────────────────────────────────
# 2. Text Preprocessing
# ─────────────────────────────────────────────
def preprocess(text):
    """Convert text to lowercase and remove special characters."""
    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    return text

df['clean_question'] = df['question'].apply(preprocess)

# ─────────────────────────────────────────────
# 3. TF-IDF Vectorizer
# ─────────────────────────────────────────────
vectorizer = TfidfVectorizer()
tfidf_matrix = vectorizer.fit_transform(df['clean_question'])

# ─────────────────────────────────────────────
# 4. Find Best Matching Answer
# ─────────────────────────────────────────────
def get_answer(user_query, threshold=0.2):
    """
    Takes a user question, converts it to TF-IDF vector,
    computes cosine similarity with all FAQ questions,
    and returns the best matching answer.
    """
    # Preprocess and vectorize the user query
    clean_query = preprocess(user_query)
    query_vector = vectorizer.transform([clean_query])

    # Compute cosine similarity between query and all FAQ questions
    similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()

    # Get the index of the highest similarity score
    best_match_idx = np.argmax(similarities)
    best_score = similarities[best_match_idx]

    if best_score < threshold:
        return "Sorry, I couldn't find a relevant answer. Please try rephrasing your question."

    matched_question = df['question'].iloc[best_match_idx]
    answer = df['answer'].iloc[best_match_idx]
    confidence = round(best_score * 100, 2)

    return f"Answer: {answer}\n(Matched: '{matched_question}' | Confidence: {confidence}%)"

# ─────────────────────────────────────────────
# 5. Chatbot Loop
# ─────────────────────────────────────────────
def run_chatbot():
    print("=" * 60)
    print("   FAQ Chatbot — AI/ML Knowledge Base")
    print("   Type 'quit' to exit")
    print("=" * 60)

    while True:
        user_input = input("\nYou: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ['quit', 'exit', 'bye']:
            print("Chatbot: Goodbye! Have a great day!")
            break

        response = get_answer(user_input)
        print(f"\nChatbot: {response}")

if __name__ == "__main__":
    run_chatbot()
