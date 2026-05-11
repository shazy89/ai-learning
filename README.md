# AI Agents Starter

This folder is a simple from-scratch agent setup that matches your lesson structure, but uses your Together AI configuration.

## Files

- `main.py` contains:
  - a simple `client.chat.completions.create(...)` example
  - the `Agent` class with message history
  - the `Thought / Action / PAUSE / Observation` loop
  - a runnable sample question
- `together_client.py` builds the OpenAI-compatible client for Together AI
- `.env.example` shows the environment variables you need

## Setup

**Mac/Linux:**
```bash
cd ai-learning
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

**Windows (PowerShell):**
```powershell
cd ai-learning
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env
```

Then add your real `TOGETHER_API_KEY` to `.env`.

## Run

**Mac/Linux:**
```bash
python3 main.py
```

**Windows (PowerShell):**
```powershell
python main.py
```

You should see:

1. A simple one-shot completion
2. The agent loop reasoning through the dog-weight question

## What to edit next

- Change `prompt` in `main.py` to define your agent's behavior
- Add more tools to `known_actions`
- Replace the sample `question` with your own task
- Swap `TOGETHER_MODEL` in `.env` if you want a different model
