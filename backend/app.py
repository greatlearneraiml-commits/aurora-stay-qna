
import os

from flask import Flask, request, jsonify
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from rag_utils import retrieve, rag


# Configuration
EMBED_MODEL = "HarishMaths/Hotel-Policy-Embedding"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTORSTORE_PATH = os.path.join(BASE_DIR, "faiss_index")

DEFAULT_K = 10
DEFAULT_MODEL = os.getenv("MODEL_NAME", "gpt-4o-mini")
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_MAX_TOKENS = 512


# Create the Flask application.
rag_api = Flask("Aurora Stay API")


# Load the embedding model and the trusted FAISS index once at startup.
embeddings = HuggingFaceEmbeddings(
    model_name=EMBED_MODEL,
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True},
)

vectorstore = FAISS.load_local(
    VECTORSTORE_PATH,
    embeddings,
    allow_dangerous_deserialization=True
)

print(f"Vectors stored: {vectorstore.index.ntotal}")


@rag_api.get("/")
def home():
    return "Welcome to the Aurora Stay RAG API!"


@rag_api.post("/v1/relevant_chunks")
def relevant_chunks():
    data = request.get_json()

    query = data["query"]
    k = data.get("k", DEFAULT_K)

    chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore
    )

    return jsonify({
        "query": query,
        "k": k,
        "relevant_chunks": chunks
    })


@rag_api.post("/v1/answer_with_relevant_chunks")
def answer_with_relevant_chunks():
    data = request.get_json()

    query = data["query"]
    k = data.get("k", DEFAULT_K)
    model_name = data.get("model_name", DEFAULT_MODEL)
    temperature = data.get("temperature", DEFAULT_TEMPERATURE)
    top_p = data.get("top_p", DEFAULT_TOP_P)
    max_tokens = data.get("max_tokens", DEFAULT_MAX_TOKENS)

    answer, chunks = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    return jsonify({
        "query": query,
        "k": k,
        "model_name": model_name,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "relevant_chunks": chunks,
        "answer": answer
    })


@rag_api.post("/v1/answer")
def answer():
    data = request.get_json()

    query = data["query"]
    k = data.get("k", DEFAULT_K)
    model_name = data.get("model_name", DEFAULT_MODEL)
    temperature = data.get("temperature", DEFAULT_TEMPERATURE)
    top_p = data.get("top_p", DEFAULT_TOP_P)
    max_tokens = data.get("max_tokens", DEFAULT_MAX_TOKENS)

    generated_answer, _ = rag(
        query=query,
        k=k,
        model_name=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        vectorstore=vectorstore
    )

    return jsonify({"answer": generated_answer})


if __name__ == "__main__":
    rag_api.run(host="0.0.0.0", port=5000, debug=False)
