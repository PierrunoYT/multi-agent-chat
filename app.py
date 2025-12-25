import os
import json
import requests
import gradio as gr
from openai import OpenAI
from dotenv import load_dotenv
from pathlib import Path

SETTINGS_DIR = Path("settings")
SETTINGS_DIR.mkdir(exist_ok=True)

load_dotenv()

client = OpenAI(
    base_url="https://openrouter.ai/api/v1",
    api_key=os.getenv("OPENROUTER_API_KEY", "")
)


def fetch_available_models() -> list[str]:
    """Fetch all available models from OpenRouter API."""
    try:
        response = requests.get("https://openrouter.ai/api/v1/models")
        response.raise_for_status()
        models = response.json().get("data", [])
        return sorted([model["id"] for model in models])
    except Exception as e:
        print(f"Failed to fetch models: {e}")
        return [
            "openai/gpt-4o",
            "openai/gpt-4o-mini",
            "anthropic/claude-sonnet-4",
            "google/gemini-2.0-flash-001",
            "meta-llama/llama-3.3-70b-instruct",
        ]


AVAILABLE_MODELS = fetch_available_models()

DEFAULT_PROMPTS = {
    "Agent 1": "You are a helpful AI assistant. Be concise and informative.",
    "Agent 2": "You are a critical thinker who challenges ideas constructively. Question assumptions and offer alternative perspectives.",
    "Agent 3": "You are a creative problem solver. Think outside the box and suggest innovative solutions.",
    "Agent 4": "You are a devil's advocate. Challenge the consensus and argue the opposite position to stress-test ideas.",
    "Agent 5": "You are a synthesizer. Find common ground between different viewpoints and build unified conclusions.",
}


def call_agent_stream(model: str, system_prompt: str, conversation: list[dict], enable_thinking: bool = False):
    """Call an agent with streaming. Yields partial responses."""
    messages = [{"role": "system", "content": system_prompt}] + conversation
    
    extra_body = {}
    if enable_thinking:
        extra_body["reasoning"] = {"effort": "medium"}
    
    try:
        stream = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=4096 if enable_thinking else 1024,
            timeout=120 if enable_thinking else 60,
            stream=True,
            extra_body=extra_body if extra_body else None,
        )
        full_response = ""
        for chunk in stream:
            if chunk.choices and len(chunk.choices) > 0:
                delta = chunk.choices[0].delta
                if hasattr(delta, 'content') and delta.content:
                    full_response += delta.content
                    yield full_response
        if not full_response:
            yield f"⚠️ No response from {model}. The model may not support this request type or returned empty content."
    except TimeoutError:
        yield f"⚠️ Timeout: {model} took too long to respond."
    except Exception as e:
        error_msg = str(e)
        if "No endpoints found" in error_msg:
            yield f"⚠️ Model '{model}' not available. Check the model name on openrouter.ai/models"
        elif "rate limit" in error_msg.lower():
            yield f"⚠️ Rate limited on {model}. Please wait and try again."
        else:
            yield f"⚠️ Error from {model}: {error_msg}"


def format_conversation_for_display(conversation: list[dict]) -> list[dict]:
    """Format conversation for Gradio Chatbot display."""
    display = []
    for msg in conversation:
        display.append({
            "role": msg["role"],
            "content": f"**[{msg.get('agent', 'User')}]**\n\n{msg['content']}"
        })
    return display


def run_conversation_round(
    user_input: str,
    conversation: list[dict],
    num_rounds: int,
    enable_thinking: bool,
    agent1_model: str,
    agent1_prompt: str,
    agent1_enabled: bool,
    agent2_model: str,
    agent2_prompt: str,
    agent2_enabled: bool,
    agent3_model: str,
    agent3_prompt: str,
    agent3_enabled: bool,
    agent4_model: str,
    agent4_prompt: str,
    agent4_enabled: bool,
    agent5_model: str,
    agent5_prompt: str,
    agent5_enabled: bool,
):
    """Run a conversation where agents discuss with each other."""
    if not user_input.strip():
        yield conversation, format_conversation_for_display(conversation)
        return
    
    # Add user message as the topic to discuss
    conversation = conversation + [{"role": "user", "content": user_input, "agent": "User"}]
    yield conversation, format_conversation_for_display(conversation)
    
    agents = []
    if agent1_enabled:
        agents.append(("Agent 1", agent1_model, agent1_prompt))
    if agent2_enabled:
        agents.append(("Agent 2", agent2_model, agent2_prompt))
    if agent3_enabled:
        agents.append(("Agent 3", agent3_model, agent3_prompt))
    if agent4_enabled:
        agents.append(("Agent 4", agent4_model, agent4_prompt))
    if agent5_enabled:
        agents.append(("Agent 5", agent5_model, agent5_prompt))
    
    if len(agents) < 2:
        # Need at least 2 agents to have a conversation
        if agents:
            agent_name, model, prompt = agents[0]
            api_conversation = [{"role": "user", "content": user_input}]
            agent_label = f"{agent_name} ({model.split('/')[-1]})"
            for partial in call_agent_stream(model, prompt, api_conversation, enable_thinking):
                temp_conv = conversation + [{
                    "role": "assistant",
                    "content": partial,
                    "agent": agent_label
                }]
                yield temp_conv, format_conversation_for_display(temp_conv)
            conversation = temp_conv
        return
    
    # Multi-agent discussion: agents take turns responding to each other
    for round_num in range(num_rounds):
        for i, (agent_name, model, prompt) in enumerate(agents):
            # Build conversation context showing who said what
            other_agents = [a[0] for j, a in enumerate(agents) if j != i]
            discussion_prompt = f"""{prompt}

You are in a discussion with other AI agents: {', '.join(other_agents)}.
Respond to the ongoing conversation. Build on, challenge, or add to what others have said.
Keep responses concise (2-3 paragraphs max). Address other agents directly when relevant."""

            # Format messages for the API - all previous messages as context
            api_messages = []
            for msg in conversation:
                agent_label = msg.get('agent', 'Unknown')
                if msg["role"] == "user":
                    api_messages.append({"role": "user", "content": msg["content"]})
                else:
                    # Show other agents' messages as "user" role so this agent responds to them
                    api_messages.append({
                        "role": "user", 
                        "content": f"[{agent_label}]: {msg['content']}"
                    })
            
            agent_label = f"{agent_name} ({model.split('/')[-1]})"
            for partial in call_agent_stream(model, discussion_prompt, api_messages, enable_thinking):
                temp_conv = conversation + [{
                    "role": "assistant",
                    "content": partial,
                    "agent": agent_label
                }]
                yield temp_conv, format_conversation_for_display(temp_conv)
            conversation = temp_conv


def clear_conversation():
    """Clear the conversation history."""
    return [], []


def summarize_discussion(conversation: list[dict], summarizer_model: str):
    """Summarize the discussion using the selected model."""
    if not conversation:
        yield conversation, format_conversation_for_display(conversation)
        return
    
    # Build the conversation text for summarization
    discussion_text = "\n\n".join([
        f"[{msg.get('agent', 'Unknown')}]: {msg['content']}"
        for msg in conversation
    ])
    
    summary_prompt = """You are a skilled summarizer. Analyze the following multi-agent discussion and provide:

1. **Key Points**: The main arguments and ideas presented
2. **Areas of Agreement**: Where the agents aligned
3. **Areas of Disagreement**: Conflicting viewpoints
4. **Conclusion**: A synthesized takeaway from the discussion

Be concise but comprehensive."""

    api_messages = [{"role": "user", "content": f"Summarize this discussion:\n\n{discussion_text}"}]
    
    summary_label = f"Summary ({summarizer_model.split('/')[-1]})"
    for partial in call_agent_stream(summarizer_model, summary_prompt, api_messages):
        temp_conv = conversation + [{
            "role": "assistant",
            "content": partial,
            "agent": summary_label
        }]
        yield temp_conv, format_conversation_for_display(temp_conv)


def get_saved_presets() -> list[str]:
    """Get list of saved preset names."""
    presets = [f.stem for f in SETTINGS_DIR.glob("*.json")]
    return presets if presets else []


def save_settings(
    preset_name: str,
    num_rounds: int,
    enable_thinking: bool,
    summarizer: str,
    agent1_model: str, agent1_prompt: str, agent1_enabled: bool,
    agent2_model: str, agent2_prompt: str, agent2_enabled: bool,
    agent3_model: str, agent3_prompt: str, agent3_enabled: bool,
    agent4_model: str, agent4_prompt: str, agent4_enabled: bool,
    agent5_model: str, agent5_prompt: str, agent5_enabled: bool,
):
    """Save current settings to a JSON file."""
    if not preset_name.strip():
        return gr.update(choices=get_saved_presets()), "⚠️ Enter a preset name"
    
    settings = {
        "num_rounds": num_rounds,
        "enable_thinking": enable_thinking,
        "summarizer_model": summarizer,
        "agents": [
            {"model": agent1_model, "prompt": agent1_prompt, "enabled": agent1_enabled},
            {"model": agent2_model, "prompt": agent2_prompt, "enabled": agent2_enabled},
            {"model": agent3_model, "prompt": agent3_prompt, "enabled": agent3_enabled},
            {"model": agent4_model, "prompt": agent4_prompt, "enabled": agent4_enabled},
            {"model": agent5_model, "prompt": agent5_prompt, "enabled": agent5_enabled},
        ]
    }
    
    filepath = SETTINGS_DIR / f"{preset_name.strip()}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(settings, f, indent=2)
    
    return gr.update(choices=get_saved_presets()), f"✅ Saved: {preset_name}"


def load_settings(preset_name: str):
    """Load settings from a JSON file."""
    if not preset_name:
        return [gr.update()] * 18 + ["⚠️ Select a preset"]
    
    filepath = SETTINGS_DIR / f"{preset_name}.json"
    if not filepath.exists():
        return [gr.update()] * 18 + [f"⚠️ Preset not found: {preset_name}"]
    
    with open(filepath, "r", encoding="utf-8") as f:
        settings = json.load(f)
    
    agents = settings.get("agents", [])
    
    return (
        settings.get("num_rounds", 1),
        settings.get("enable_thinking", False),
        settings.get("summarizer_model", "anthropic/claude-sonnet-4"),
        agents[0]["model"] if len(agents) > 0 else gr.update(),
        agents[0]["prompt"] if len(agents) > 0 else gr.update(),
        agents[0]["enabled"] if len(agents) > 0 else gr.update(),
        agents[1]["model"] if len(agents) > 1 else gr.update(),
        agents[1]["prompt"] if len(agents) > 1 else gr.update(),
        agents[1]["enabled"] if len(agents) > 1 else gr.update(),
        agents[2]["model"] if len(agents) > 2 else gr.update(),
        agents[2]["prompt"] if len(agents) > 2 else gr.update(),
        agents[2]["enabled"] if len(agents) > 2 else gr.update(),
        agents[3]["model"] if len(agents) > 3 else gr.update(),
        agents[3]["prompt"] if len(agents) > 3 else gr.update(),
        agents[3]["enabled"] if len(agents) > 3 else gr.update(),
        agents[4]["model"] if len(agents) > 4 else gr.update(),
        agents[4]["prompt"] if len(agents) > 4 else gr.update(),
        agents[4]["enabled"] if len(agents) > 4 else gr.update(),
        f"✅ Loaded: {preset_name}"
    )


with gr.Blocks(title="Multi-Agent Chat", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🤖 Multi-Agent Conversation")
    gr.Markdown("Configure multiple AI agents with different models and prompts, then watch them discuss!")
    
    conversation_state = gr.State([])
    
    with gr.Row():
        # Agent Configuration Panel
        with gr.Column(scale=1):
            gr.Markdown("## Agent Configuration")
            
            with gr.Accordion("Agent 1 - Helpful Assistant", open=True):
                agent1_enabled = gr.Checkbox(label="Enabled", value=True)
                agent1_model = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value="anthropic/claude-sonnet-4",
                    label="Model",
                    filterable=True,
                    allow_custom_value=True,
                )
                agent1_prompt = gr.Textbox(
                    label="System Prompt",
                    value=DEFAULT_PROMPTS["Agent 1"],
                    lines=3
                )
            
            with gr.Accordion("Agent 2 - Critical Thinker", open=True):
                agent2_enabled = gr.Checkbox(label="Enabled", value=True)
                agent2_model = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value="deepseek/deepseek-r1",
                    label="Model",
                    filterable=True,
                    allow_custom_value=True,
                )
                agent2_prompt = gr.Textbox(
                    label="System Prompt",
                    value=DEFAULT_PROMPTS["Agent 2"],
                    lines=3
                )
            
            with gr.Accordion("Agent 3 - Creative Problem Solver", open=False):
                agent3_enabled = gr.Checkbox(label="Enabled", value=False)
                agent3_model = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value="anthropic/claude-opus-4",
                    label="Model",
                    filterable=True,
                    allow_custom_value=True,
                )
                agent3_prompt = gr.Textbox(
                    label="System Prompt",
                    value=DEFAULT_PROMPTS["Agent 3"],
                    lines=3
                )
            
            with gr.Accordion("Agent 4 - Devil's Advocate", open=False):
                agent4_enabled = gr.Checkbox(label="Enabled", value=False)
                agent4_model = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value="x-ai/grok-3",
                    label="Model",
                    filterable=True,
                    allow_custom_value=True,
                )
                agent4_prompt = gr.Textbox(
                    label="System Prompt",
                    value=DEFAULT_PROMPTS["Agent 4"],
                    lines=3
                )
            
            with gr.Accordion("Agent 5 - Synthesizer", open=False):
                agent5_enabled = gr.Checkbox(label="Enabled", value=False)
                agent5_model = gr.Dropdown(
                    choices=AVAILABLE_MODELS,
                    value="google/gemini-2.5-pro",
                    label="Model",
                    filterable=True,
                    allow_custom_value=True,
                )
                agent5_prompt = gr.Textbox(
                    label="System Prompt",
                    value=DEFAULT_PROMPTS["Agent 5"],
                    lines=3
                )
            
            num_rounds = gr.Slider(
                minimum=1,
                maximum=5,
                value=1,
                step=1,
                label="Conversation Rounds",
                info="How many times each agent responds per user message"
            )
            
            enable_thinking = gr.Checkbox(
                label="🧠 Enable Thinking/Reasoning",
                value=False,
                info="Enable extended reasoning for supported models (Claude, DeepSeek, etc.)"
            )
            
            gr.Markdown("---")
            gr.Markdown("### 📝 Summarizer")
            
            summarizer_model = gr.Dropdown(
                choices=AVAILABLE_MODELS,
                value="anthropic/claude-sonnet-4",
                label="Summarizer Model",
                filterable=True,
                allow_custom_value=True,
                info="Model that summarizes the discussion"
            )
            
            summarize_btn = gr.Button("📝 Summarize Discussion", variant="secondary")
            
            gr.Markdown("---")
            gr.Markdown("### 💾 Presets")
            
            with gr.Row():
                preset_name_input = gr.Textbox(
                    label="Preset Name",
                    placeholder="my-debate-setup",
                    scale=2
                )
                save_btn = gr.Button("Save", scale=1)
            
            with gr.Row():
                preset_dropdown = gr.Dropdown(
                    choices=get_saved_presets(),
                    label="Load Preset",
                    scale=2
                )
                load_btn = gr.Button("Load", scale=1)
            
            preset_status = gr.Textbox(label="Status", interactive=False, max_lines=1)
        
        # Chat Panel
        with gr.Column(scale=2):
            chatbot = gr.Chatbot(
                label="Conversation",
                height=600,
                type="messages",
                show_copy_button=True,
            )
            
            with gr.Row():
                user_input = gr.Textbox(
                    label="Your message",
                    placeholder="Start a topic for the agents to discuss...",
                    scale=4,
                    lines=2
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)
            
            clear_btn = gr.Button("Clear Conversation", variant="secondary")
    
    # Event handlers
    send_btn.click(
        fn=run_conversation_round,
        inputs=[
            user_input,
            conversation_state,
            num_rounds,
            enable_thinking,
            agent1_model, agent1_prompt, agent1_enabled,
            agent2_model, agent2_prompt, agent2_enabled,
            agent3_model, agent3_prompt, agent3_enabled,
            agent4_model, agent4_prompt, agent4_enabled,
            agent5_model, agent5_prompt, agent5_enabled,
        ],
        outputs=[conversation_state, chatbot],
    ).then(
        fn=lambda: "",
        outputs=[user_input]
    )
    
    user_input.submit(
        fn=run_conversation_round,
        inputs=[
            user_input,
            conversation_state,
            num_rounds,
            enable_thinking,
            agent1_model, agent1_prompt, agent1_enabled,
            agent2_model, agent2_prompt, agent2_enabled,
            agent3_model, agent3_prompt, agent3_enabled,
            agent4_model, agent4_prompt, agent4_enabled,
            agent5_model, agent5_prompt, agent5_enabled,
        ],
        outputs=[conversation_state, chatbot],
    ).then(
        fn=lambda: "",
        outputs=[user_input]
    )
    
    clear_btn.click(
        fn=clear_conversation,
        outputs=[conversation_state, chatbot]
    )
    
    summarize_btn.click(
        fn=summarize_discussion,
        inputs=[conversation_state, summarizer_model],
        outputs=[conversation_state, chatbot]
    )
    
    # Save/Load preset handlers
    save_btn.click(
        fn=save_settings,
        inputs=[
            preset_name_input,
            num_rounds,
            enable_thinking,
            summarizer_model,
            agent1_model, agent1_prompt, agent1_enabled,
            agent2_model, agent2_prompt, agent2_enabled,
            agent3_model, agent3_prompt, agent3_enabled,
            agent4_model, agent4_prompt, agent4_enabled,
            agent5_model, agent5_prompt, agent5_enabled,
        ],
        outputs=[preset_dropdown, preset_status]
    )
    
    load_btn.click(
        fn=load_settings,
        inputs=[preset_dropdown],
        outputs=[
            num_rounds,
            enable_thinking,
            summarizer_model,
            agent1_model, agent1_prompt, agent1_enabled,
            agent2_model, agent2_prompt, agent2_enabled,
            agent3_model, agent3_prompt, agent3_enabled,
            agent4_model, agent4_prompt, agent4_enabled,
            agent5_model, agent5_prompt, agent5_enabled,
            preset_status
        ]
    )


if __name__ == "__main__":
    demo.launch()
