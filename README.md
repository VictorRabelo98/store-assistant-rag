# Store Assistant: RAG and AI agent

**[Try it online](https://store-assistant-rag.streamlit.app/)** (if the app is asleep, wake it up and wait a minute)

An AI assistant that answers customers of a small store. It finds the right information, writes a short answer, and says "I don't have this information" when it doesn't know.

This is a study project. Pequi Gifts, the store, is fictional, and so is all its data.

![The chat page of the Pequi Gifts assistant](assets/screenshot.png)

## The problem

Small stores answer the same questions every day: prices, delivery, returns, opening hours. A chatbot can help, but a wrong answer about a price or a refund costs money. So the assistant must use only the store's own information.

## How it works

```mermaid
flowchart LR
    Q[Customer question] --> A[Agent: Gemini]
    A -->|price, stock| D[(SQL database)]
    A -->|delivery, returns, hours| S[Semantic search]
    D --> A
    S --> A
    A --> R[Short answer]
```

The agent chooses the tool. The Python code runs it, so the AI model never touches the database directly.

I built it in steps:

| File | What it does |
|---|---|
| `PARTS/step1_search.py` | Search by words (TF-IDF) |
| `PARTS/step2_semantic_search.py` | Search by meaning (embeddings) |
| `PARTS/step2b_rag.py` | RAG: search, then Gemini writes the answer with its source |
| `PARTS/step3_agent.py` | Agent that chooses between the database and the texts |
| `PARTS/app.py` | Chat page (Streamlit) that shows where each answer came from |

## Example

```
Customer:  How much are the mugs, and can I return one?
   [tool] get_product({'name': 'mug'})
   [tool] search_store_info({'question': 'returns'})
Assistant: Custom photo mugs are R$ 45.00 (with 12 in stock) and custom name mugs
           are R$ 39.90 (sold out). Yes, you can return a product within 7 days
           if you keep the box and the receipt.
```

## Results

| Version | Test | Correct |
|---|---|---|
| Search by words | 8 questions | 6 |
| Search by meaning | 15 questions, including harder ones | 15 |

This is a small test, and I adjusted the project while looking at these questions. It shows that the idea works, not that it is always right.

## What I learned

- **Words are not meaning.** "How can I get my money back?" failed in the first version because the text says "refund". Embeddings fixed it.
- **A similar text is not always an answer.** "Can I pay with Bitcoin?" scored 0.45, higher than the refund question (0.41). No score limit can separate them, so the model has to read the text.
- **The prompt can be the problem.** The assistant refused "Do you deliver on Sunday?" even with the right text. The search was correct, so I changed the rules in the prompt and tested everything again.
- **New content can change old results.** When I added the store location, all the tests passed, but the score of one question that should be rejected went from 0.12 to 0.26, close to the limit of 0.30. So I run the tests after every change.
- **The cloud is a different environment.** The app worked on my computer but was blank online, because the API key wasn't configured there. Now it shows a clear message.

## Limitations

- In the example above, the mugs are custom products, but the store text doesn't say if custom products can be returned. The assistant says "yes". In a real project, I would ask the store owner before launch.
- It has only 6 short texts and 5 products.
- It works in English only.
- The page shows the old messages, but the AI answers each question alone. It doesn't understand "Can I return it?" after a question about a mug.
- Limits protect the API key: 10 questions per visit and 200 per day for everyone. The daily counter restarts if the app restarts.

## How to run

You need Python and a Gemini API key from [Google AI Studio](https://aistudio.google.com).

```
git clone https://github.com/VictorRabelo98/store-assistant-rag.git
cd store-assistant-rag
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On Mac or Linux, use `source .venv/bin/activate`.

Create a file called `.env` in the main folder:

```
GEMINI_API_KEY=your_key
```

Open the chat page:

```
streamlit run PARTS/app.py
```

Or run the agent in the terminal:

```
python PARTS/step3_agent.py
```

Steps 1 and 2 don't need a key. The first run of step 2 downloads a free model of about 90 MB.

## Next steps

- A tool for questions like "What can I buy with 50 reais?"
- Memory for the AI, so it understands follow-up questions
- A bigger test with new questions, plus speed and cost

## Tools

Python, SQL (SQLite), scikit-learn, FastEmbed, Gemini API, Streamlit

## Author

**Victor Rabelo**, junior data analyst from Brasília, Brazil.
[Portfolio](https://vrcvictor.github.io/portfolio_site) · [LinkedIn](https://linkedin.com/in/victor-rabelo-98dc) · [GitHub](https://github.com/VictorRabelo98)

I built this project with an AI assistant as a tutor.
