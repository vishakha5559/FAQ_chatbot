# FAQ Chatbot — Retrieval-Based Question Answering

A Python-based chatbot that answers user questions by finding the most relevant match from a FAQ dataset using **TF-IDF vectorization** and **Cosine Similarity**.

---

## How It Works

1. All FAQ questions are converted into TF-IDF vectors
2. When a user asks a question, it is also converted into a TF-IDF vector
3. Cosine similarity is computed between the user query and all FAQ vectors
4. The FAQ with the highest similarity score is returned as the answer

This is conceptually similar to how **RAG (Retrieval-Augmented Generation)** systems work — encode → retrieve → respond.

---

## Project Structure

```
faq_chatbot/
│
├── chatbot.py          # Main chatbot script
├── requirements.txt    # Dependencies
└── README.md           # Project documentation
```

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| Python | Core language |
| Scikit-learn | TF-IDF Vectorizer, Cosine Similarity |
| Pandas | Data handling |
| NumPy | Numerical operations |
| Re (regex) | Text preprocessing |

---

## How to Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run the chatbot
python chatbot.py
```

---

## Sample Output

```
============================================================
   FAQ Chatbot — AI/ML Knowledge Base
   Type 'quit' to exit
============================================================

You: what is machine learning?

Chatbot: Answer: Machine Learning is a subset of AI where machines learn from data
and improve their performance over time without being explicitly programmed.
(Matched: 'What is machine learning?' | Confidence: 89.5%)
```

---

## Key Concepts Used

- **TF-IDF (Term Frequency-Inverse Document Frequency):** Converts text into numerical vectors based on word importance
- **Cosine Similarity:** Measures the angle between two vectors to find how similar they are
- **Text Preprocessing:** Lowercasing and removing special characters for cleaner matching
- **Threshold Filtering:** Rejects low-confidence matches to avoid wrong answers

---

## Author

**Vishakha**
- Email: official.vishakha06@gmail.com
- LinkedIn: [LinkedIn Profile](https://www.linkedin.com/in/vishakha-pal-6301b032b/)
