"""
Store Assistant - Step 3: an agent that chooses where to look

  Rules of the store (returns, delivery, hours) -> TEXT, with the search from step 2
  Price and stock                               -> DATABASE, with SQL

Needs step2_semantic_search.py and .env in the same folder. Nothing new to install.
Run:    python step3_agent.py
"""
import json
import os
import sqlite3

from dotenv import load_dotenv
from google import genai

from step2_semantic_search import search

load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    raise SystemExit("No key found. Create a .env file with: GEMINI_API_KEY=your_key")

client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
MODEL = "gemini-3.5-flash-lite"

# 1. DATABASE: a small one, in memory. It is created again on every run.
# check_same_thread=False: the chat page can ask from a different thread
db = sqlite3.connect(":memory:", check_same_thread=False)
db.execute("CREATE TABLE products (name TEXT, price REAL, stock INTEGER)")
db.executemany(
    "INSERT INTO products VALUES (?, ?, ?)",
    [
        ("Custom photo mug", 45.00, 12),
        ("Custom name mug", 39.90, 0),
        ("Photo frame", 59.90, 7),
        ("Custom T-shirt", 79.90, 20),
        ("Keychain", 15.00, 50),
    ],
)


# 2. TOOLS: normal Python functions that the LLM can ask us to run
def get_product(name):
    """Find products by name. The ? keeps the SQL safe from bad input."""
    rows = db.execute(
        "SELECT name, price, stock FROM products WHERE name LIKE ?", (f"%{name}%",)
    ).fetchall()
    return [{"name": n, "price_brl": p, "stock": s} for n, p, s in rows]


def search_store_info(question):
    """Use the search from step 2."""
    chunk, score, good_enough = search(question)
    return chunk if good_enough else {"result": "nothing found"}


TOOLS = {"get_product": get_product, "search_store_info": search_store_info}

# 3. TOOL DESCRIPTIONS: the LLM reads these to decide which tool to use
TOOL_DESCRIPTIONS = [
    {
        "type": "function",
        "name": "get_product",
        "description": "Get the current price and stock of products in the store database.",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "One singular word, for example: mug"}
            },
            "required": ["name"],
        },
    },
    {
        "type": "function",
        "name": "search_store_info",
        "description": "Search the store rules: delivery, returns, payment, opening hours, custom items, store location.",
        "parameters": {
            "type": "object",
            "properties": {
                "question": {"type": "string", "description": "A question about ONE topic"}
            },
            "required": ["question"],
        },
    },
]

NO_ANSWER = "I don't have this information."
RULES = f"""You answer customers of a small store.
Always use the tools to find information. Do not use other knowledge.
If a question has two parts, use the right tool for each part.
Prices are in Brazilian reais (R$). If the stock is 0, say the product is sold out.
When a text gives a complete list of days, hours or options, anything outside that list is a "no".
If the tools do not give the answer, reply exactly: {NO_ANSWER}
Answer in one to three short sentences."""


# 4. AGENT LOOP: the LLM asks for a tool, we run it, we send the result back
def ask(question, max_turns=5, tools_used=None):
    """Answer a question. If you pass a list in tools_used, the tool names go into it."""
    message, previous_id = question, None
    for _ in range(max_turns):
        options = {"previous_interaction_id": previous_id} if previous_id else {}
        reply = client.interactions.create(
            model=MODEL,
            system_instruction=RULES,
            tools=TOOL_DESCRIPTIONS,
            input=message,
            **options,
        )
        calls = [step for step in reply.steps if step.type == "function_call"]
        if not calls:
            return reply.output_text.strip()  # no more tools: this is the answer

        message = []
        for call in calls:
            print(f"   [tool] {call.name}({call.arguments})")
            if tools_used is not None:
                tools_used.append(call.name)
            result = TOOLS[call.name](**call.arguments)
            message.append(
                {
                    "type": "function_result",
                    "name": call.name,
                    "call_id": call.id,
                    "result": [{"type": "text", "text": json.dumps(result)}],
                }
            )
        previous_id = reply.id
    return NO_ANSWER  # safety limit: the agent can't run forever


QUESTIONS = [
    "How much is the photo frame?",
    "How can I get my money back?",
    "How much are the mugs, and can I return one?",
    "Do you sell bicycles?",
]

if __name__ == "__main__":
    for question in QUESTIONS:
        print(f"Customer:  {question}")
        print(f"Assistant: {ask(question)}\n")
