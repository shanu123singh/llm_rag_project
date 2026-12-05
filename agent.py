from typing import Literal

from langgraph.graph import (
    StateGraph,
    MessagesState,
    START,
    END
)

from langgraph.checkpoint.memory import (
    InMemorySaver
)

from langchain_core.messages import (
    HumanMessage,
    AIMessage
)

from config import client, LLM_MODEL

from policies import document_agent
from IT_agent import it_agent
from connect import hr_agent


# =========================================
# STEP 1: STATE
# =========================================

class AgentState(MessagesState):

    route: str

    question: str


# =========================================
# STEP 2: SUPERVISOR NODE
# =========================================

def supervisor(state: AgentState):

    question = state["messages"][-1].content

    history = "\n".join(
        f"{message.type}: {message.content}"
        for message in state["messages"][-6:]
    )

    prompt = f"""
    You are the supervisor of an
    AI Enterprise Assistant of
    NexaTech Solutions Pvt. Ltd.

    Your responsibility is to understand
    employee questions and route them to
    the most appropriate agent.

    Available agents:

    1. it
       - Technical support
       - Laptop and hardware problems
       - Software access
       - Password reset
       - IT security
       - IT support tickets
       - Network connectivity issues

    2. document
       - General company policies
       - Working hours
       - Company information
       - Company document summaries
       - Organizational rules
       - General administrative policies

    3. hr
       - Employee information
       - Employee leave balance
       - Leave application status
       - Employee attendance records
       - Employee designation
       - Employee joining date
       - Probation status
       - Performance reviews
       - HR policies
       - Leave policies
       - Employee employment status

    Routing rules:

    - Technical questions must go to it.
    - Employee-specific information must go to hr.
    - HR and leave policy questions must go to hr.
    - General company document questions must
      go to document.

    Recent conversation:
    {history}

    Latest question:
    {question}

    Select the most appropriate agent.

    Return only one word:

    it, document or hr

    Do not provide explanations.
    """

    response = client.models.generate_content(
        model=LLM_MODEL,
        contents=prompt
    )

    route = (response.text or "").strip().lower()

    if route not in ["it", "document", "hr"]:

        route = "document"

    return {
        "route": route,
        "question": question
    }


# =========================================
# STEP 3: DOCUMENT NODE
# =========================================

def document_node(state: AgentState):

    answer = document_agent(
        state["question"]
    )

    return {
        "messages": [
            AIMessage(content=answer)
        ]
    }


# =========================================
# STEP 4: IT NODE
# =========================================

def it_node(state: AgentState):

    answer = it_agent(
        state["question"]
    )

    return {
        "messages": [
            AIMessage(content=answer)
        ]
    }


# =========================================
# STEP 5: HR NODE
# =========================================

def hr_node(state: AgentState):

    answer = hr_agent(
        state["question"]
    )

    return {
        "messages": [
            AIMessage(content=answer)
        ]
    }


# =========================================
# STEP 6: ROUTING FUNCTION
# =========================================

def route_agent(
    state: AgentState
) -> Literal["it", "document", "hr"]:

    return state["route"]


# =========================================
# STEP 7: CREATE LANGGRAPH
# =========================================

builder = StateGraph(AgentState)


# Register nodes

builder.add_node(
    "supervisor",
    supervisor
)

builder.add_node(
    "it",
    it_node
)

builder.add_node(
    "document",
    document_node
)

builder.add_node(
    "hr",
    hr_node
)


# Starting point

builder.add_edge(
    START,
    "supervisor"
)


# Conditional routing

builder.add_conditional_edges(
    "supervisor",
    route_agent,
    {
        "it": "it",
        "document": "document",
        "hr": "hr"
    }
)


# Ending points

builder.add_edge(
    "it",
    END
)

builder.add_edge(
    "document",
    END
)

builder.add_edge(
    "hr",
    END
)


# =========================================
# STEP 8: MEMORY AND COMPILATION
# =========================================

memory = InMemorySaver()

graph = builder.compile(
    checkpointer=memory
)