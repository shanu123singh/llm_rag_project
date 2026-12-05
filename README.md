# AI Enterprise Assistant

## Project Overview

AI Enterprise Assistant is an intelligent multi-agent system designed to automate employee support, company document retrieval, HR queries, and IT troubleshooting. It integrates Generative AI, Large Language Models (LLMs), Retrieval-Augmented Generation (RAG), LangGraph, and Model Context Protocol (MCP) to provide intelligent, context-aware responses.

The system uses a LangGraph supervisor to understand user intent and automatically route queries to the appropriate specialized agent.

## Key Features

- **Document Agent:** Retrieves company policies, working hours, rules, and organizational information using RAG.
- **IT Support Agent:** Provides technical guidance for hardware, software, networking, server performance, and IT security issues.
- **HR Agent:** Retrieves employee information, leave balances, attendance records, and HR policies.
- **LangGraph Supervisor:** Automatically identifies user intent and routes queries to the appropriate agent.
- **MCP Server:** Exposes specialized agents as standardized MCP tools.
- **MCP Client:** Discovers and executes available tools through standardized communication.
- **Conversation Memory:** Maintains conversation context in normal chatbot mode.
- **Error Handling:** Handles API failures, quota limitations, and network connectivity issues.

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Core application development |
| Google Gemini | Large Language Model |
| LangChain | AI agents and tool calling |
| LangGraph | Multi-agent orchestration |
| RAG | Context-aware information retrieval |
| MCP | Client-server tool communication |
| NumPy | Cosine similarity and vector operations |
| PyPDF | PDF document extraction |
| JSON | Document chunk storage |
| Python-dotenv | Environment variable management |
| Asyncio | Asynchronous MCP communication |

## System Architecture

User Query → MCP Client → MCP Server → LangGraph Supervisor → Specialized Agent → RAG & Gemini LLM → Final Response

The LangGraph supervisor intelligently selects one of the three specialized agents based on the user's requirements.

## Available MCP Tools

- `document_support` — Company document and policy retrieval.
- `it_support` — Technical support and troubleshooting.
- `hr_support` — Employee information and HR assistance.
- `enterprise_assistant` — Automatic agent selection through LangGraph.

## Installation and Setup

1. Clone the GitHub repository.
2. Create a Python virtual environment.
3. Install dependencies from `requirements.txt`.
4. Create a `.env` file and configure your Gemini API key.
5. Run the application using normal chatbot mode or MCP client mode.

**Install dependencies:**

`python -m pip install -r requirements.txt`

**Environment configuration:**

`GEMINI_API_KEY=your_api_key_here`

**Run normal chatbot:**

`python main.py`

**Run MCP server:**

`python main.py --mcp`

**Run MCP client:**

`python mcp_client.py`

## Example Queries

- What is the company leave policy?
- How can I reset my password?
- How many leaves does Rahul Sharma have?
- What are the company working hours?
- How can I monitor server performance?
- Show employee ID 1 information.

## Project Objectives

The primary objective is to develop a practical enterprise AI solution that combines intelligent information retrieval, autonomous agent selection, tool calling, and standardized MCP communication within a unified architecture.

## Future Enhancements

- Finance and Operations Agents.
- Advanced Agentic RAG.
- SQL database integration.
- Persistent conversation memory.
- Employee authentication and role-based access control.
- Automatic LLM fallback and retry mechanisms.
- FastAPI backend integration.
- Streamlit-based user interface.
- Docker and cloud deployment.

## Disclaimer

This project is developed for educational and demonstration purposes. Company policies and employee records are fictional sample data. Real-world deployment requires authentication, data security, and production-level access controls.

OUTPUT--
=======================================================
AI Enterprise Assistant - MCP
=======================================================
MCP Server connected successfully!

Available MCP Tools:
- document_support
- it_support
- hr_support
- enterprise_assistant

User: company leaves policy

Agent Response:
Selected Agent: HR

Here is the summary of the **Leave Policy** at NexaTech Solutions Pvt. Ltd.:

### 1. Leave Entitlements (Annual)
* **Casual Leave (CL):** 12 days per calendar year
* **Sick Leave (SL):** 10 days per calendar year
* **Earned Leave (EL):** 15 days per calendar year

### 2. Notice & Application Guidelines
* **Casual Leave:** Must be requested at least **2 working days** in advance.
* **Earned Leave:** Requests for 5 or more consecutive working days must be submitted at least **7 working days** in advance.
* **Sick Leave:** For unexpected illness, notify your manager as soon as possible and submit the leave request upon return. A medical certificate may be requested for sick leave exceeding **3 consecutive working days**.

### 3. Carry-Forward & Expiry Rules
* **Earned Leave:** Up to **10 unused days** can be carried forward into the next calendar year.
* **Casual & Sick Leave:** Unused days expire at the end of each calendar year.
