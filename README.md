# 🤖 Multi-Agent Conversation

A Gradio-based web application that enables multiple AI agents to have discussions with each other. Configure up to 5 agents with different LLM models and system prompts, then watch them debate, collaborate, and build on each other's ideas.

## Features

- **Multi-Agent Discussions**: Configure 2-5 AI agents with different personalities and models
- **Model Flexibility**: Uses OpenRouter API to access 100+ LLM models (GPT-4, Claude, Gemini, Llama, etc.)
- **Thinking Mode**: Enable reasoning/chain-of-thought for supported models
- **Conversation Rounds**: Control how many times each agent responds per topic
- **Discussion Summarizer**: Generate summaries of agent conversations
- **Preset System**: Save and load agent configurations

## Setup

1. Clone the repository

2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Create a `.env` file with your OpenRouter API key:
   ```
   OPENROUTER_API_KEY=your-openrouter-api-key-here
   ```
   Get your API key at [openrouter.ai](https://openrouter.ai)

4. Run the application:
   ```bash
   python app.py
   ```

5. Open http://localhost:7860 in your browser

## Default Agent Roles

| Agent | Role | Description |
|-------|------|-------------|
| Agent 1 | Helpful Assistant | Concise and informative responses |
| Agent 2 | Critical Thinker | Challenges ideas and questions assumptions |
| Agent 3 | Creative Problem Solver | Innovative and outside-the-box solutions |
| Agent 4 | Devil's Advocate | Argues opposite positions to stress-test ideas |
| Agent 5 | Synthesizer | Finds common ground and builds conclusions |

## Usage

1. Enable/disable agents and select models for each
2. Customize system prompts to define agent personalities
3. Set the number of conversation rounds
4. Enter a topic or question for agents to discuss
5. Use "Summarize Discussion" to get a synthesis of the conversation
6. Save your configuration as a preset for later use

## Requirements

- Python 3.10+
- OpenRouter API key
