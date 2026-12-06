
import os

import requests
import streamlit as st


# ---------------------------------------------------------
# Configuration
# ---------------------------------------------------------

# For separate deployments, set BACKEND_URL to the backend's URL.
# The default works when both services run on the same machine.
BACKEND_URL = os.getenv(
    "BACKEND_URL",
    "http://localhost:7860"
).rstrip("/")


# ---------------------------------------------------------
# Page configuration
# ---------------------------------------------------------

st.set_page_config(
    page_title="AuroraStay Policy Assistant",
    page_icon="🏨",
    layout="wide"
)


# ---------------------------------------------------------
# Sidebar: model parameters
# ---------------------------------------------------------

with st.sidebar:
    st.header("⚙️ Parameters")

    k = st.slider(
        "Chunks to retrieve (K)",
        min_value=1,
        max_value=10,
        value=10,
        help="Number of policy chunks sent to the model."
    )

    temperature = st.slider(
        "Temperature",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.1,
        help="Lower values generally produce more focused answers."
    )

    max_tokens = st.slider(
        "Maximum answer tokens",
        min_value=64,
        max_value=2048,
        value=512,
        step=64
    )


# ---------------------------------------------------------
# Main page
# ---------------------------------------------------------

st.title("🏨 AuroraStay Policy Assistant")
st.write("Ask a question about AuroraStay hotel policies.")

response_type = st.radio(
    "Response mode",
    ["Answer only", "Answer + Relevant Chunks"],
    horizontal=True
)

query = st.text_input(
    "Your question",
    placeholder="e.g., What time can I check in at ASH-CHI Loop?"
)


# ---------------------------------------------------------
# Submit the question to the backend
# ---------------------------------------------------------

if st.button("Submit", type="primary"):

    if not query.strip():
        st.warning("Please enter a question.")

    else:
        if response_type == "Answer only":
            endpoint = "/v1/answer"
        else:
            endpoint = "/v1/answer_with_relevant_chunks"

        payload = {
            "query": query.strip(),
            "k": k,
            "temperature": temperature,
            "max_tokens": max_tokens
        }

        try:
            with st.spinner("Finding the answer..."):
                response = requests.post(
                    f"{BACKEND_URL}{endpoint}",
                    json=payload,
                    timeout=180
                )

            if response.status_code == 200:
                result = response.json()

                st.subheader("Answer")
                st.write(result["answer"])

                if response_type == "Answer + Relevant Chunks":
                    st.subheader("Relevant Chunks")

                    for i, chunk in enumerate(
                        result["relevant_chunks"],
                        start=1
                    ):
                        with st.expander(f"Chunk {i}"):
                            st.write(chunk)

            else:
                st.error(
                    "Unable to get a response from the RAG API. "
                    f"Status code: {response.status_code}"
                )

        except requests.exceptions.Timeout:
            st.error(
                "The backend took too long to respond. Please try again."
            )

        except requests.exceptions.RequestException:
            st.error(
                "Unable to connect to the RAG API. "
                "Please check that the backend is running and "
                "BACKEND_URL is configured correctly."
            )
