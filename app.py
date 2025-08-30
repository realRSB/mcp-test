import asyncio
import os
from pathlib import Path
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from mcp_use import MCPAgent, MCPClient

async def run_memory_chat():
    load_dotenv()  # Loads GROQ_API_KEY into env if present

    if not os.getenv("GROQ_API_KEY"):
        raise RuntimeError("GROQ_API_KEY is not set. Add it to your .env")

    config_file = Path("browser_mcp.json")
    if not config_file.exists():
        raise FileNotFoundError(f"Config not found: {config_file.resolve()}")

    print("Initializing Chat...")

    client = MCPClient.from_config_file(str(config_file))
    # Verify the model string against Groq’s current catalog
    llm = ChatGroq(model="llama-3.3-70b-versatile")

    agent = MCPAgent(
        llm=llm,
        client=client,
        max_steps=15,
        memory_enabled=True
    )

    print("\n===== Interactive MCP Chat =====")
    print("Type 'exit' or 'quit' to end the conversation")
    print("Type 'clear' to clear conversation history")
    print("===================================\n")

    try:
        while True:
            try:
                user_input = input("\nYou: ")
            except EOFError:
                print("\nEnding conversation...")
                break

            cmd = user_input.strip().lower()
            if cmd in {"exit", "quit"}:
                print("Ending conversation...")
                break

            if cmd == "clear":
                if hasattr(agent, "clear_conversation_history"):
                    agent.clear_conversation_history()
                    print("Conversation history cleared.")
                else:
                    print("Clear not supported by this agent.")
                continue

            print("\nAssistant: ", end="", flush=True)
            try:
                # Optional: add a timeout so a tool doesn’t hang forever
                response = await asyncio.wait_for(agent.run(user_input), timeout=120)
                print(response)
            except asyncio.TimeoutError:
                print("\nError: Response timed out.")
            except Exception as e:
                print(f"\nError: {e}")

    except KeyboardInterrupt:
        print("\nInterrupted. Shutting down...")
    finally:
        try:
            if client and getattr(client, "sessions", None):
                await client.close_all_sessions()
        except Exception:
            pass

if __name__ == "__main__":
    asyncio.run(run_memory_chat())
