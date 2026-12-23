"""
Store Assistant - Step 2B: full RAG (search + an LLM that writes the answer)

Needs step2_semantic_search.py in the same folder.
Setup:  pip install google-genai python-dotenv
        Create a file called .env with one line:  GEMINI_API_KEY=your_key
Run:    python step2b_rag.py
"""
import os

from dotenv import load_dotenv
from google import genai

from step2_semantic_search import search

# 1. KEY: read it from the .env file. Never write the key in the code.
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    raise SystemExit("No key found. Create a .env file with: GEMINI_API_KEY=your_key")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"

# 2. RULES for the LLM. This is the "prompt".
NO_ANSWER = "I don't have this information."
RULES = f"""You answer customers of a small store.
Use ONLY the store text you receive. Do not use other knowledge.
You can make simple logical conclusions from the store text.
When the text gives a complete list of days, hours or options, anything outside that list is a "no". Explain what the store does offer.
If the store text is not about the customer's topic, reply exactly: {NO_ANSWER}
Answer in one or two short sentences."""



def answer(question):
    """Search first. Then the LLM writes an answer from the text we found."""
    chunk, score, good_enough = search(question)
    if not good_enough:
        return NO_ANSWER, None, score  # too far: we don't even call the LLM

    result = client.interactions.create(
        model=MODEL,
        system_instruction=RULES,
        input=f"Store text: {chunk['text']}\n\nCustomer question: {question}",
    )
    text = result.output_text.strip()
    source = None if NO_ANSWER in text else chunk["source"]
    return text, source, score


# 3. TRY IT: the last question never reaches the LLM. Do you know why?
QUESTIONS = [
    "How can I get my money back?",
    "Do you deliver on Sunday?",
    "Can I pay with Bitcoin?",
    "Who won the World Cup?",
]

if __name__ == "__main__":
    for question in QUESTIONS:
        text, source, score = answer(question)
        print(f"Customer:  {question}")
        print(f"Assistant: {text}")
        print(f"           source: {source}  |  search score: {score:.2f}\n")
