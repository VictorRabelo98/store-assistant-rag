"""
Store Assistant - Step 2A: search by MEANING (embeddings)

Step 1 compared words. This step compares meaning.
Setup:  pip install fastembed
Run:    python step2_semantic_search.py

The first run downloads a small free model, so it needs internet.
After that it runs on your computer. No API key. All store data is fictional.
"""
import numpy as np
from fastembed import TextEmbedding

# 1. DOCUMENTS: the chunks from step 1, plus the location
CHUNKS = [
    {"source": "delivery.md", "text": "We deliver orders in Brasilia from Monday to Saturday. Delivery takes up to two days."},
    {"source": "returns.md", "text": "You can return a product within 7 days. Keep the box and the receipt to get a refund."},
    {"source": "payment.md", "text": "We accept Pix, credit card and debit card. You can pay in three installments."},
    {"source": "hours.md", "text": "The store opens at 9 am and closes at 6 pm. We are closed on Sunday."},
    {"source": "custom.md", "text": "We make custom gifts with your name or photo. Custom items need five days to be ready."},
    {"source": "location.md", "text": "The store is in Asa Norte, Brasilia, Brazil. We are a small gift shop."},
]

# 2. MODEL: it turns a text into a list of 384 numbers (an "embedding")
model = TextEmbedding("sentence-transformers/all-MiniLM-L6-v2")


def embed(texts):
    """Turn texts into vectors of length 1, so a simple dot product = similarity."""
    vectors = np.array(list(model.embed(texts)))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


# 3. INDEX: one vector for each chunk
index = embed([c["text"] for c in CHUNKS])

# 4. Below this score, the text is too far from the question
MIN_SCORE = 0.30


def search(question):
    """Return the best chunk, its score, and whether the score is good enough."""
    scores = index @ embed([question])[0]
    best = int(scores.argmax())
    return CHUNKS[best], float(scores[best]), bool(scores[best] >= MIN_SCORE)


# 5. TEST: step 1 questions plus seven new ones (None = should say "I don't know")
TESTS = [
    ("Can I return a product?", "returns.md"),
    ("Do you accept Pix?", "payment.md"),
    ("Are you closed on Sunday?", "hours.md"),
    ("Can you make a gift with my photo?", "custom.md"),
    ("How long does delivery take?", "delivery.md"),
    ("Who won the World Cup?", None),
    ("How can I get my money back?", "returns.md"),
    ("When will my package arrive?", "delivery.md"),
    # Harder: they sound like store questions, but some have no text that can help
    ("Do you have parking?", None),
    ("Do you sell bicycles?", None),
    ("What is the price of a mug?", None),
    ("Can I pay with Bitcoin?", "payment.md"),
    ("Do you deliver on Sunday?", "delivery.md"),
    ("Are you open at 8 pm?", "hours.md"),
    ("Where is the store?", "location.md"),
]

if __name__ == "__main__":
    correct = 0
    for question, expected in TESTS:
        chunk, score, good_enough = search(question)
        found = chunk["source"] if good_enough else None
        ok = found == expected
        correct += ok
        print(f"{'OK  ' if ok else 'FAIL'} {score:.2f}  {question}")
        print(f"          closest: {chunk['source']}  |  answer: {found}")
    print(f"\nCorrect: {correct} of {len(TESTS)}   (MIN_SCORE = {MIN_SCORE})")
