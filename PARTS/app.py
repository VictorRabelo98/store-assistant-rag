"""
Store Assistant - Step 4: the chat page

Run from the main folder:  streamlit run PARTS/app.py
"""
import os
from datetime import date
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# Without a key the agent can't start, so say it clearly and stop here
load_dotenv()
if not os.getenv("GEMINI_API_KEY"):
    st.error("The assistant is not configured: GEMINI_API_KEY is missing.")
    st.stop()

from step3_agent import ask  # noqa: E402

MAX_QUESTIONS = 10  # for each visitor
MAX_PER_DAY = 200  # for all visitors together
MAX_LETTERS = 300  # long questions cost more
MASCOT = str(Path(__file__).parent.parent / "assets" / "mascot.png")
AVATARS = {"assistant": MASCOT, "user": ":material/person:"}
SOURCES = {"get_product": "product database", "search_store_info": "store rules"}
EXAMPLES = [
    "How much are the mugs?",
    "Do you deliver on Sunday?",
    "How can I get my money back?",
]

st.set_page_config(page_title="Pequi Gifts", page_icon=MASCOT)


@st.cache_resource
def daily_counter():
    """One counter shared by all visitors. It restarts if the app restarts."""
    return {"day": date.today(), "count": 0}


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

# 3. LIMITS: protect the Gemini key
counter = daily_counter()
if counter["day"] != date.today():
    counter.update(day=date.today(), count=0)

if counter["count"] >= MAX_PER_DAY:
    st.info("This demo reached its limit for today. Please come back tomorrow.")
    st.stop()
if len(st.session_state.messages) // 2 >= MAX_QUESTIONS:
    st.info("You reached the question limit for this demo.")
    st.stop()

# 4. QUESTION: typed, or from one of the example buttons
question = st.chat_input("Type your question", max_chars=MAX_LETTERS)
examples = st.empty()
if not st.session_state.messages and not question:
    with examples.container():
        for example in EXAMPLES:
            if st.button(example):
                question = example
if question:
    examples.empty()
    counter["count"] += 1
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
