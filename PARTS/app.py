"""
Store Assistant - Step 4: the chat page

Run from the main folder:  streamlit run PARTS/app.py
"""
from pathlib import Path

import streamlit as st

from step3_agent import ask

MAX_QUESTIONS = 10
MASCOT = str(Path(__file__).parent.parent / "assets" / "mascot.png")
AVATARS = {"assistant": MASCOT, "user": ":material/person:"}
SOURCES = {"get_product": "product database", "search_store_info": "store rules"}
EXAMPLES = [
    "How much are the mugs?",
    "Do you deliver on Sunday?",
    "How can I get my money back?",
]

st.set_page_config(page_title="Pequi Gifts", page_icon=MASCOT)


def show(role, text, sources=()):
    """Show one message. The \\$ stops Streamlit from reading prices as math."""
    with st.chat_message(role, avatar=AVATARS[role]):
        st.write(text.replace("$", "\\$"))
        if sources:
            st.caption("Looked in: " + ", ".join(sources))


# 1. HEADER
logo, title = st.columns([1, 5], vertical_alignment="center")
logo.image(MASCOT, width=96)
title.title("Pequi Gifts")
title.write("Ask me about prices, delivery, returns or opening hours.")

# 2. MEMORY: Streamlit runs this file again after every question.
#    session_state keeps the messages between runs.
if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    show(**message)

# 3. LIMIT: protects the Gemini key
if len(st.session_state.messages) // 2 >= MAX_QUESTIONS:
    st.info("You reached the question limit for this demo.")
    st.stop()

# 4. QUESTION: typed, or from one of the example buttons
question = st.chat_input("Type your question")
examples = st.empty()
if not st.session_state.messages and not question:
    with examples.container():
        for example in EXAMPLES:
            if st.button(example):
                question = example
if question:
    examples.empty()
    show("user", question)
    tools = []
    with st.spinner("Looking for the answer..."):
        try:
            answer = ask(question, tools_used=tools)
        except Exception as error:
            print("ERROR:", error)  # details go to the terminal, not to the customer
            answer = "Something went wrong. Please try again."
    sources = list(dict.fromkeys(SOURCES[tool] for tool in tools))

    # 5. SAVE both messages, then draw the page again
    st.session_state.messages.append({"role": "user", "text": question})
    st.session_state.messages.append({"role": "assistant", "text": answer, "sources": sources})
    st.rerun()
