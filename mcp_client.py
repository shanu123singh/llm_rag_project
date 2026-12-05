import asyncio
import sys
import os
import traceback

from pathlib import Path
from dotenv import load_dotenv

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


BASE_DIR = Path(__file__).resolve().parent

load_dotenv(BASE_DIR / ".env")


# =========================================
# STEP 1: CONFIGURE MCP SERVER
# =========================================

server_params = StdioServerParameters(
    command=sys.executable,

    args=[
        "-u",
        str(BASE_DIR / "main.py"),
        "--mcp"
    ],

    cwd=str(BASE_DIR),

    env=os.environ.copy()
)


# =========================================
# STEP 2: CONNECT TO MCP SERVER
# =========================================

async def main():

    try:

        with open(
            BASE_DIR / "mcp_server_error.log",
            "w",
            encoding="utf-8"
        ) as error_log:

            async with stdio_client(
                server_params,
                errlog=error_log
            ) as (read, write):

                async with ClientSession(
                    read,
                    write
                ) as session:

                    await session.initialize()

                    print("=" * 55)
                    print("AI Enterprise Assistant - MCP")
                    print("=" * 55)

                    print("MCP Server connected successfully!")


                    # Discover available tools

                    tools = await session.list_tools()

                    print("\nAvailable MCP Tools:")

                    for tool in tools.tools:

                        print("-", tool.name)


                    # User interaction

                    while True:

                        question = await asyncio.to_thread(
                            input,
                            "\nUser: "
                        )

                        question = question.strip()

                        if question.lower() in ["exit", "quit"]:

                            print("MCP Client disconnected.")

                            break

                        if not question:

                            continue

                        try:

                            result = await session.call_tool(
                                "enterprise_assistant",

                                arguments={
                                    "question": question
                                }
                            )

                            if result.isError:

                                print("\nMCP Tool Error:")

                            else:

                                print("\nAgent Response:")

                            for content in result.content:

                                if content.type == "text":

                                    print(content.text)

                        except Exception as e:

                            print("Tool Error:", e)

    except Exception as e:

        print("\nMCP Connection Error:", e)

        traceback.print_exc()

        print(
            "\nCheck mcp_server_error.log "
            "for server-side errors."
        )


if __name__ == "__main__":

    asyncio.run(main())