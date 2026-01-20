import os
import json
import subprocess
import logging
from langchain_core.tools import tool
from langchain_community.tools.tavily_search import TavilySearchResults
from langchain_community.utilities import ArxivAPIWrapper

from config import TAVILY_API_KEY

logger = logging.getLogger("tools_search")

# Set Tavily API key in environment
if TAVILY_API_KEY:
    os.environ["TAVILY_API_KEY"] = TAVILY_API_KEY

# Initialize wrappers
tavily = TavilySearchResults(max_results=3)
arxiv = ArxivAPIWrapper(top_k_results=3, doc_content_chars_max=2000)


@tool
def run_python_code(code: str) -> str:
    """
    Execute Python code to perform mathematical calculations or simulations.
    Use this tool to verify the solution to a problem.
    The code should print the final result to stdout.
    """
    print(f"\n    [TOOL] 🐍 Executing Python Code...")
    try:
        # Run the code in a separate process
        result = subprocess.run(
            ["python3", "-c", code],
            capture_output=True,
            text=True,
            timeout=60
        )
        if result.returncode == 0:
            output = result.stdout.strip()
            print(f"    [TOOL] ✅ Output: {output[:100]}{'...' if len(output) > 100 else ''}")
            return f"Execution Result:\n{result.stdout}"
        else:
            print(f"    [TOOL] ❌ Error: {result.stderr[:100]}...")
            return f"Execution Error:\n{result.stderr}"
    except subprocess.TimeoutExpired:
        print(f"    [TOOL] ⏰ Timeout (60s)")
        return "Error: Code execution timed out (60 seconds)"
    except Exception as e:
        print(f"    [TOOL] 💥 Error: {e}")
        return f"Error executing code: {e}"


@tool
def save_problem_to_file(problem_data: str, filename: str = "data/generated_problems.json") -> str:
    """
    Save the generated problem to a JSON file.
    This tool requires human approval before execution.
    
    Args:
        problem_data: A JSON string containing the problem 'id', 'statement', 'answer', 'solution'.
        filename: The file to save to (default: data/generated_problems.json).
    """
    try:
        new_problem = json.loads(problem_data)
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(filename), exist_ok=True)
        
        # Load existing data
        if os.path.exists(filename):
            with open(filename, "r", encoding="utf-8") as f:
                try:
                    data = json.load(f)
                except json.JSONDecodeError:
                    data = []
        else:
            data = []
            
        # Append new problem
        data.append(new_problem)
        
        # Write back
        with open(filename, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
            
        return f"Successfully saved problem {new_problem.get('id')} to {filename}"
    except Exception as e:
        return f"Error saving problem: {e}"


@tool
def tavily_search(query: str) -> str:
    """
    Search the web for real-world contexts, mathematical applications, or similar problems.
    Useful for finding inspiration for problem settings.
    """
    print(f"\n    [TOOL] 🌍 Tavily Search: '{query}'")
    logger.info(f"[TAVILY] query: {query}")
    try:
        result = tavily.invoke(query)
        summary = str(result)[:200] + "..." if len(str(result)) > 200 else str(result)
        print(f"    [TOOL] 🔍 Found: {summary}")
        logger.info(f"[TAVILY] result (trunc): {summary}")
        return str(result)
    except Exception as e:
        print(f"    [TOOL] 💥 Search Error: {e}")
        logger.warning(f"[TAVILY] error: {e}")
        return f"Error performing web search: {e}"


@tool
def arxiv_search(query: str) -> str:
    """
    Search Arxiv for mathematical theorems, papers, or advanced concepts.
    Useful for finding deep mathematical connections or obscure theorems.
    """
    print(f"\n    [TOOL] 📜 Arxiv Search: '{query}'")
    logger.info(f"[ARXIV] query: {query}")
    try:
        result = arxiv.run(query)
        summary = str(result)[:200] + "..." if len(str(result)) > 200 else str(result)
        print(f"    [TOOL] 🔍 Found Papers: {summary}")
        logger.info(f"[ARXIV] result (trunc): {summary}")
        return result
    except Exception as e:
        print(f"    [TOOL] 💥 Arxiv Error: {e}")
        logger.warning(f"[ARXIV] error: {e}")
        return f"Error performing Arxiv search: {e}"


@tool(parse_docstring=True)
def think_tool(reflection: str) -> str:
    """Strategic reflection tool for short-term memory (within the current conversation).

    Use after searches or computations to note findings/gaps/next steps.
    This is NOT persisted to disk; it simply records the reflection as a ToolMessage
    so the agent can recall it in subsequent turns of the same run.

    Args:
        reflection: Your reflection on findings, gaps, and next steps.

    Returns:
        Confirmation string that the reflection was recorded.
    """
    return f"Reflection recorded: {reflection}"
