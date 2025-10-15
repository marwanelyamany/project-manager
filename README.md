# AI-Powered Project Manager (Multi-Agent)

A multi-agent project management system built with Python, Streamlit, and LangChain.

## Overview

This project demonstrates a multi-agent architecture where:

- one agent breaks down high-level goals into granular tasks,
- another agent estimates time for each task,
- a third agent assigns priorities,
- and a fourth agent generates a Gantt-style timeline.

The system is designed to show orchestration skills beyond a single prompt chain.

## Tech Stack

- Python
- Streamlit
- LangChain Agents
- Groq
- LLaMA3 (via `llama-cpp-python`)
- Multi-agent orchestration via LCEL

## Setup

1. Create a virtual environment:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
```

3. Optional Windows note:

- If you want local LLaMA support on Windows, enable Windows long path support and then install `llama-cpp-python` manually:

```powershell
python -m pip install llama-cpp-python
```

4. Set environment variables in `.env`:

```text
OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_API_BASE=https://openrouter.ai/api/v1
GROQ_API_KEY=your_groq_api_key
LLAMA_MODEL_PATH=path/to/llama3/model.bin
```

4. Run the app:

```powershell
streamlit run streamlit_app.py
```

## Notes

- `Groq` and `LLaMA3` support may require additional configuration depending on your model provider.
- The app is scaffolded to support multi-agent orchestration using LangChain's flexible chain and tool abstractions.
