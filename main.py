import sys
import traceback

from uuid import uuid4
from contextlib import redirect_stdout

# =========================================
# STEP 1: SELECT APPLICATION MODE
# =========================================

MCP_MODE = "--mcp" in sys.argv

# Redirect debugging output during imports

if MCP_MODE:

    with redirect_stdout(sys.stderr):

        from agent import graph
        from policies import document_agent
        from IT_agent import it_agent
        from connect import hr_agent

else:

    from agent import graph
    from policies import document_agent
    from IT_agent import it_agent
    from connect import hr_agent


from langchain_core.messages import HumanMessage
from mcp.server.fastmcp import FastMCP


# =========================================
# STEP 2: INITIALIZE MCP SERVER
# =========================================

mcp = FastMCP("AI-Enterprise-Assistant")


# =========================================
# STEP 3: EXTRACT RESPONSE CONTENT
# =========================================

def extract_response(content):

    if isinstance(content, str):

        return content

    elif isinstance(content, list):

        return "\n".join(
            block.get("text", "")
            if isinstance(block, dict)
            else str(block)
            for block in content
            if isinstance(block, str)
            or (
                isinstance(block, dict)
                and block.get("type") == "text"
            )
        )

    return str(content)


# =========================================
# STEP 4: DOCUMENT AGENT MCP TOOL
# =========================================

@mcp.tool()
def document_support(question: str) -> str:
    """
    Retrieve company documents, working hours,
    company rules and general policies.
    """

    with redirect_stdout(sys.stderr):

        return document_agent(question)


# =========================================
# STEP 5: IT AGENT MCP TOOL
# =========================================

@mcp.tool()
def it_support(question: str) -> str:
    """
    Answer technical support questions about
    hardware, software, networks and IT policies.
    """

    with redirect_stdout(sys.stderr):

        return it_agent(question)


# =========================================
# STEP 6: HR AGENT MCP TOOL
# =========================================

@mcp.tool()
def hr_support(question: str) -> str:
    """
    Retrieve fictional employee information,
    leave balances, attendance and HR policies.
    """

    with redirect_stdout(sys.stderr):

        return hr_agent(question)


# =========================================
# STEP 7: LANGGRAPH MCP TOOL
# =========================================

@mcp.tool()
def enterprise_assistant(question: str) -> str:
    """
    Automatically select the appropriate
    Document, IT Support or HR Agent
    using the LangGraph supervisor.
    """

    if not question.strip():

        return "Please enter a valid question."

    config = {
        "configurable": {
            "thread_id": str(uuid4())
        },
        "recursion_limit": 25
    }

    try:

        # Prevent RAG debugging output from
        # interfering with MCP communication

        with redirect_stdout(sys.stderr):

            result = graph.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content=question
                        )
                    ]
                },
                config=config
            )

        messages = result.get("messages", [])

        if not messages:

            return "No response generated."

        selected_agent = result.get(
            "route",
            "unknown"
        )

        answer = extract_response(
            messages[-1].content
        )

        return (
            f"Selected Agent: {str(selected_agent).upper()}\n\n"
            f"{answer or 'No response generated.'}"
        )

    except Exception:

        traceback.print_exc(file=sys.stderr)

        raise


# =========================================
# STEP 8: NORMAL CHATBOT
# =========================================

def main():

    print("=" * 55)
    print("AI Enterprise Assistant")
    print("NexaTech Solutions Pvt. Ltd.")
    print("=" * 55)

    print("\nAvailable Agents:")

    print("1. Document Agent")
    print("2. IT Support Agent")
    print("3. HR Agent")

    print("\nType 'exit' to stop the program.")
    print("Type 'clear' to start a new conversation.")

    config = {
        "configurable": {
            "thread_id": str(uuid4())
        },
        "recursion_limit": 25
    }

    agent_names = {
        "document": "Document Agent",
        "it": "IT Support Agent",
        "hr": "HR Agent",
        "finance": "Finance Agent",
        "operations": "Operations Agent"
    }

    while True:

        try:

            question = input("\nUser: ").strip()

            # Exit application

            if question.lower() in ["exit", "quit"]:

                print(
                    "\nThank you for using "
                    "AI Enterprise Assistant."
                )

                break

            # Start a new conversation

            if question.lower() == "clear":

                config["configurable"]["thread_id"] = (
                    str(uuid4())
                )

                print("New conversation started.")

                continue

            # Validate question

            if not question:

                print("Please enter a valid question.")

                continue

            # Invoke LangGraph supervisor

            result = graph.invoke(
                {
                    "messages": [
                        HumanMessage(
                            content=question
                        )
                    ]
                },
                config=config
            )

            # Identify selected agent

            selected_agent = result.get(
                "route",
                "unknown"
            )

            agent_name = agent_names.get(
                selected_agent,
                "Unknown Agent"
            )

            print(f"\nSelected Agent: {agent_name}")

            # Extract response

            messages = result.get("messages", [])

            if not messages:

                print("No response generated.")

                continue

            final_response = messages[-1]

            answer = extract_response(
                final_response.content
            )

            # Display final answer

            print("\n" + "-" * 55)

            print(
                f"{agent_name}: "
                f"{answer or 'No response generated.'}"
            )

            print("-" * 55)

        except (KeyboardInterrupt, EOFError):

            print("\nApplication stopped.")

            break

        except Exception as e:

            print("\nError:", e)

            traceback.print_exc()


# =========================================
# STEP 9: START APPLICATION
# =========================================

if __name__ == "__main__":

    if MCP_MODE:

        print(
            "Starting MCP Server...",
            file=sys.stderr,
            flush=True
        )

        mcp.run(transport="stdio")

    else:

        main()