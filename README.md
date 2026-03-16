# MCP Gemini Server

A Model Context Protocol (MCP) server that integrates with the Gemini AI API and provides file management capabilities.

## Features

- **ask_gemini**: Query the Gemini AI model with natural language questions
- **save_response**: Save responses to files with optional custom filenames
- **read_response**: Read previously saved responses
- **list_responses**: List all saved response files

## Setup

1. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure environment**:
   Create a `.env` file in the project root:
   ```
   GEMINI_API_KEY=your_api_key_here
   ANTHROPIC_API_KEY=your_anthropic_key_here
   ```

3. **Run the server**:
   ```bash
   python mcp_server/server.py
   ```

## Project Structure

```
mcp/
├── mcp_server/           # Main MCP server package
│   ├── __init__.py
│   └── server.py        # MCP server implementation
├── responses/           # Directory for saved responses
├── pyproject.toml       # Project configuration
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Tools Available

### ask_gemini
Ask the Gemini AI model a question.

**Input**:
- `question` (string, required): The question to ask

**Output**: AI-generated response

### save_response
Save content to a file.

**Input**:
- `content` (string, required): The content to save
- `filename` (string, optional): Custom filename

**Output**: Confirmation with filename

### read_response
Read a previously saved response.

**Input**:
- `filename` (string, required): The file to read

**Output**: File contents

### list_responses
List all saved responses.

**Output**: List of filenames in the responses directory

## Development

Install dev dependencies:
```bash
pip install -e ".[dev]"
```

Run tests:
```bash
pytest
```

Format code:
```bash
black mcp_server/
```

Type checking:
```bash
mypy mcp_server/
```
