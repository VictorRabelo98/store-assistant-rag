"""
Store Assistant - Step 1: search (the "R" in RAG)

No AI model and no API key yet. This step only FINDS the right text.
Setup:  pip install scikit-learn
Run:    python step1_search.py

All store data here is fictional.
"""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 1. DOCUMENTS: each item is one "chunk" (a small piece of text)
CHUNKS = [
    {"source": "delivery.md", "text": "We deliver orders in Brasilia from Monday to Saturday. Delivery takes up to two days."},
    {"source": "returns.md", "text": "You can return a product within 7 days. Keep the box and the receipt to get a refund."},
    {"source": "payment.md", "text": "We accept Pix, credit card and debit card. You can pay in three installments."},
    {"source": "hours.md", "text": "The store opens at 9 am and closes at 6 pm. We are closed on Sunday."},
    {"source": "custom.md", "text": "We make custom gifts with your name or photo. Custom items need five days to be ready."},
]

# 2. INDEX: turn each text into numbers, so the computer can compare them
vectorizer = TfidfVectorizer(stop_words="english")
index = vectorizer.fit_transform([c["text"] for c in CHUNKS])

# 3. If the best score is below this, we say "I don't know"
MIN_SCORE = 0.15


def search(question):
    """Return the best chunk and its score. The chunk is None if nothing is close."""
    question_vector = vectorizer.transform([question])
    scores = cosine_similarity(question_vector, index)[0]
    best = scores.argmax()
    if scores[best] < MIN_SCORE:
        return None, scores[best]
    return CHUNKS[best], scores[best]


# 4. TEST: questions with the source we expect (None = should say "I don't know")
TESTS = [
    ("Can I return a product?", "returns.md"),
    ("Do you accept Pix?", "payment.md"),
    ("Are you closed on Sunday?", "hours.md"),
    ("Can you make a gift with my photo?", "custom.md"),
    ("How long does delivery take?", "delivery.md"),
    ("Who won the World Cup?", None),
    ("How can I get my money back?", "returns.md"),
    ("When will my package arrive?", "delivery.md"),
]

if __name__ == "__main__":
    correct = 0
    for question, expected in TESTS:
        chunk, score = search(question)
        found = chunk["source"] if chunk else None
        ok = found == expected
        correct += ok
        print(f"{'OK  ' if ok else 'FAIL'} {score:.2f}  {question}  ->  {found}")
    print(f"\nCorrect: {correct} of {len(TESTS)}")
