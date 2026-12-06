
import os
import re

from langchain_openai import ChatOpenAI


def retrieve(query: str, k: int = 10, vectorstore=None) -> list[str]:
    """
    Retrieve filtered chunks.

    - Prioritize an exact property-code match.
    - Add noise-policy guidance for noise-related questions.
    - Remove chunks dedicated to a different single property.
    - Fill remaining positions with semantic-search results.
    """

    if vectorstore is None:
        raise ValueError("A vectorstore must be provided.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    stored_docs = list(vectorstore.docstore._dict.values())
    selected_docs = []

    # Detect a property code such as ASH-CHI or ASH-MIA.
    property_match = re.search(
        r"\bASH-[A-Z]{3}\b",
        query,
        flags=re.IGNORECASE
    )

    requested_code = (
        property_match.group(0).upper()
        if property_match
        else None
    )

    # Prioritize the first matching property chunk.
    if requested_code:
        for doc in stored_docs:
            codes = {
                code.upper()
                for code in re.findall(
                    r"\bASH-[A-Z]{3}\b",
                    doc.page_content,
                    flags=re.IGNORECASE
                )
            }

            if requested_code in codes:
                selected_docs.append(doc)
                break

    # Add quiet-hours and safety guidance for noise questions.
    noise_pattern = r"\b(loud|noisy|noise|disturbance|quiet hours)\b"

    if re.search(noise_pattern, query, flags=re.IGNORECASE):
        for doc in stored_docs:
            text = doc.page_content.lower()

            if "topic: quiet hours" in text and "noise" in text:
                selected_docs.append(doc)
                break

        for doc in stored_docs:
            text = doc.page_content.lower()

            if "immediate safety rule" in text and "911" in text:
                selected_docs.append(doc)
                break

    # Retrieve extra candidates before filtering.
    candidate_count = min(len(stored_docs), k * 3)

    semantic_docs = vectorstore.similarity_search(
        query,
        k=candidate_count
    )

    for doc in semantic_docs:
        codes = {
            code.upper()
            for code in re.findall(
                r"\bASH-[A-Z]{3}\b",
                doc.page_content,
                flags=re.IGNORECASE
            )
        }

        # Remove chunks dedicated to one different property.
        is_other_property_only = (
            requested_code is not None
            and len(codes) == 1
            and requested_code not in codes
        )

        if not is_other_property_only:
            selected_docs.append(doc)

    # Remove exact duplicate content and keep up to k chunks.
    chunks = []
    seen = set()

    for doc in selected_docs:
        normalized = " ".join(doc.page_content.split())

        if normalized in seen:
            continue

        seen.add(normalized)

        chunks.append(
            f"Content:\n{doc.page_content}\n\nMetadata:\n{doc.metadata}"
        )

        if len(chunks) >= k:
            break

    return chunks


def generate_improved(query, retrieved_chunks, model):
    """Generate an answer grounded in retrieved hotel policy information."""

    rules = """
    1. Answer using only the retrieved policy information.

    2. Do not invent policy details, charges, deadlines, or exceptions.

    3. Answer all parts of the question when the retrieved information
       supports them. Include relevant conditions and exceptions.

    4. Clearly identify who should take each action. Do not instruct
       a guest to perform a task assigned to hotel staff.

    5. Explain emergency actions only when relevant and state the
       conditions under which they apply.

    6. If a property is named, use information for that property.
       Do not transfer another property's details to it.

    7. If property-specific information is needed but the property
       is not identified, ask for the property name.

    8. Include instructions to verify the live property profile or
       booking confirmation when the source requires verification.

    9. If only part of the question is supported, answer that part
       and explain what still needs verification. If none is supported,
       say the policy information is insufficient and recommend
       checking the current policy or contacting the hotel team.

    10. If retrieved information conflicts, describe the conflict
        and recommend verification.

    11. Keep the answer focused and easy for hotel staff to understand.
    """

    prompt = f"""
You are an AI assistant answering questions about hotel policies.

User Query:
{query}

Retrieved Policy Information:
{retrieved_chunks}

Rules:
{rules}

Answer:
"""

    return model.invoke(prompt)


def rag(
    query: str,
    k: int = 10,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    """Run filtered retrieval and generate an answer."""

    chunks = retrieve(
        query=query,
        k=k,
        vectorstore=vectorstore
    )

    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
        openai_api_base=os.getenv("OPENAI_API_BASE")
    )

    response = generate_improved(
        query=query,
        retrieved_chunks=chunks,
        model=model
    )

    return response.content, chunks
