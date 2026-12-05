from config import client, LLM_MODEL
from policies import retrieve_context


# =========================================
# STEP 1: IT SUPPORT AGENT
# =========================================

def it_agent(question: str) -> str:

    # Retrieve relevant company policies

    context = retrieve_context(
        question,
        top_k=4
    )

    # Generate prompt

    prompt = f"""
    You are an IT Support Agent at
    NexaTech Solutions Pvt. Ltd.

    Your responsibilities include:

    - Hardware troubleshooting
    - Software troubleshooting
    - Network troubleshooting
    - Server performance monitoring
    - Password reset guidance
    - IT security
    - Technical support

    Company Context:
    {context}

    Employee Question:
    {question}

    Instructions:

    1. Provide clear, professional answers.
    2. Explain technical solutions step by step.
    3. Use company policies when available.
    4. If company context is insufficient, provide
       general technical guidance.
    5. Do not invent company policies.
    6. Never request passwords or OTPs.
    7. Do not claim to have checked a live server
       without actual monitoring tools.
    """

    # Generate response using Gemini

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )

    return response.text or "No response generated."