
"""
Module: app.py

Description:
    Streamlit chatbot interface for TN Scheme AI.

    Integrate natural-language Cypher generation,
    Neo4j graph retrieval and grounded answer
    generation into a pure KG-RAG application.
"""

# ==========================================================
# 1. Import Required Libraries
# ==========================================================

import logging

import streamlit as st

from cypher_generation import generate_cypher
from graph_retrieval import execute_query
from answer_generation import generate_answer


# ==========================================================
# 2. Configure Streamlit Application
# ==========================================================

st.set_page_config(
    page_title="TN Scheme AI",
    page_icon="🏛️",
    layout="wide"
)

logger = logging.getLogger(__name__)


# ==========================================================
# 3. Initialize Session State
# ==========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================================
# 4. Configure Sidebar
# ==========================================================

with st.sidebar:

    st.header("TN Scheme AI")

    st.markdown("""
    ### About

    Government Scheme Assistant powered by
    Knowledge Graph RAG.

    ### Technology Stack

    - Python
    - Streamlit
    - LangChain
    - OpenAI
    - Neo4j Aura Cloud

    ### Retrieval Method

    - Knowledge Graph
    - Cypher Queries
    - No Embeddings
    - No Vector Database
    """)

    show_details = st.checkbox(
        "Show retrieval details",
        value=False
    )

    if st.button(
        "Clear Chat",
        use_container_width=True
    ):

        st.session_state.messages = []

        st.rerun()


# ==========================================================
# 5. Display Application Header
# ==========================================================

st.title("🏛️ TN Scheme AI")

st.caption(
    "Tamil Nadu Government Scheme Assistant | "
    "Knowledge Graph RAG"
)

st.info(
    "Ask questions about government schemes, "
    "eligibility, benefits and required documents."
)


# ==========================================================
# 6. Display Existing Chat History
# ==========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================================
# 7. Accept User Question
# ==========================================================

question = st.chat_input(
    "Ask about government schemes..."
)


# ==========================================================
# 8. Execute KG-RAG Workflow
# ==========================================================

if question:

    # Store user message
    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    # Display user message
    with st.chat_message("user"):

        st.markdown(question)

    # Generate assistant response
    with st.chat_message("assistant"):

        try:

            with st.spinner(
                "Searching the Knowledge Graph..."
            ):

                # Step 1: Generate Cypher query
                cypher_query = generate_cypher(question)

                if cypher_query == "UNSUPPORTED":

                    answer = (
                        "I can assist with Tamil Nadu "
                        "government scheme information. "
                        "Please ask a related question."
                    )

                else:

                    # Step 2: Retrieve graph context
                    graph_context = execute_query(
                        cypher_query
                    )

                    # Step 3: Generate final answer
                    answer = generate_answer(
                        question,
                        graph_context
                    )

                    # Display optional retrieval details
                    if show_details:

                        with st.expander(
                            "Generated Cypher Query"
                        ):

                            st.code(
                                cypher_query,
                                language="cypher"
                            )

                        with st.expander(
                            "Retrieved Graph Context"
                        ):

                            st.json(graph_context)

            # Display generated answer
            st.markdown(answer)

        except Exception:

            # Log technical error on the server
            logger.exception("KG-RAG execution failed")

            answer = (
                "Unable to retrieve scheme information. "
                "Please try rephrasing your question "
                "or try again later."
            )

            st.error(answer)

        # Store assistant response
        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


# ==========================================================
# 9. Display Application Footer
# ==========================================================

st.divider()

st.caption(
    "TN Scheme AI | Pure Knowledge Graph RAG | "
    "Verify scheme information with official sources."
)