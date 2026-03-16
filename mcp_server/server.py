#!/usr/bin/env python3
"""MCP Server implementation for Gemini API and file management."""

import os
from typing import Optional
from dotenv import load_dotenv

from mcp.server.fastmcp import FastMCP
import google.genai as genai

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

# Initialize Gemini client
client = None
if GEMINI_API_KEY:
    client = genai.Client(api_key=GEMINI_API_KEY)
 
# Initialize MCP Server
mcp = FastMCP("mcp-gemini-server")

# Store for file responses
RESPONSES_DIR = "responses"
os.makedirs(RESPONSES_DIR, exist_ok=True)


@mcp.tool()
def ask_gemini(question: str) -> str:
    """Ask a question to the Gemini AI model.
    
    Args:
        question: The question to ask Gemini
        
    Returns:
        The response from Gemini
    """
    if not question:
        raise ValueError("Question is required")
    
    if not client:
        raise ValueError("GEMINI_API_KEY not configured")
    
    try:
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=question
        )
        return response.text
    except Exception as e:
        raise Exception(f"API Error: {str(e)}")


@mcp.tool()
def save_response(content: str, filename: Optional[str] = None) -> str:
    """Save a response to a file.
    
    Args:
        content: The content to save
        filename: Optional filename (auto-generated if not provided)
        
    Returns:
        Confirmation message with the filename
    """
    if not filename:
        # Auto-generate filename
        existing_files = os.listdir(RESPONSES_DIR)
        filename = f"response_{len(existing_files) + 1:03d}.txt"
    
    filepath = os.path.join(RESPONSES_DIR, filename)
    with open(filepath, "w", encoding="utf-8") as f:
        f.write(content)
    
    return f"Response saved to {filename}"


@mcp.tool()
def read_response(filename: str) -> str:
    """Read a saved response from a file.
    
    Args:
        filename: The filename to read
        
    Returns:
        The file contents
    """
    filepath = os.path.join(RESPONSES_DIR, filename)
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise FileNotFoundError(f"File not found: {filename}")


@mcp.tool()
def list_responses() -> str:
    """List all saved response files.
    
    Returns:
        A newline-separated list of filenames
    """
    try:
        files = os.listdir(RESPONSES_DIR)
        return "\n".join(files) if files else "No saved responses"
    except Exception as e:
        raise Exception(f"Error: {str(e)}")


if __name__ == "__main__":
    mcp.run()
