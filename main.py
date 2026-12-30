import json
import os
import asyncio
from pathlib import Path
from typing import Generator

import httpx
import google.generativeai as genai
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

BASE = Path(__file__).parent
load_dotenv(BASE / ".env")

MAX_HISTORY = 40

app = FastAPI(title="Baatein")


class Msg(BaseModel):
    role: str
    content: str


class Character(BaseModel):
    name: str
    tagline: str = ""
    persona: str = ""
    backstory: str = ""
    style: str = ""
    examples: str = ""
    scenario: str = ""
    first_message: str = ""


class ChatRequest(BaseModel):
    model: str = ""
    character: Character
    messages: list[Msg]
    summary: str = ""
    user_name: str = ""
    temperature: float = 0.8
    fallback: bool = True


class StoryRequest(BaseModel):
    model: str = ""
    messages: list[Msg]
    story_context: str = ""  # Current story situation
    story_background: str = ""  # Detailed background/world-building/rules
    user_character: str = ""  # Name of user's character
    active_characters: list[str] = []  # List of AI-controlled characters currently in scene
    temperature: float = 0.9
    fallback: bool = True


class SummarizeRequest(BaseModel):
    model: str = ""
    character: Character
    previous: str = ""
    messages: list[Msg]
    fallback: bool = True


class ImageRequest(BaseModel):
    character: Character
    messages: list[Msg]
    user_name: str = ""


# Get API provider from env
API_PROVIDER = os.getenv("API_PROVIDER", "ollama").lower()

# Model lists for each provider
OPENROUTER_MODELS = [
    {"id": "prime-intellect/intellect-4:free", "name": "Intellect-4 (Free, Smart)", "context": 128000},
    {"id": "nvidia/nemotron-3.5-lightning:free", "name": "Nemotron Lightning (Free, Fast)", "context": 128000},
    {"id": "google/gemma-4-31b-it:free", "name": "Gemma 4 31B (Free, Good)", "context": 8000},
    {"id": "z-ai/glm-5.3:free", "name": "GLM 5.3 (Free)", "context": 128000},
    {"id": "liquid/lfm-3-1.7b:free", "name": "Liquid LFM 3 (Free, Fast)", "context": 32000},
]

GEMINI_MODELS = [
    {"id": "gemini-flash-latest", "name": "Gemini Flash Latest", "context": 1000000},
    {"id": "gemini-pro-latest", "name": "Gemini Pro Latest", "context": 2000000},
    {"id": "gemini-2.5-flash", "name": "Gemini 2.5 Flash", "context": 1000000},
]

OLLAMA_MODELS = [
    {"id": "huihui_ai/qwen3-abliterated:4b", "name": "Qwen3 4B Abliterated (Uncensored, Local)", "context": 8192},
    {"id": "qwen2.5:7b", "name": "Qwen 2.5 7B (Best Hindi + Roleplay)", "context": 32000},
    {"id": "qwen2.5:14b", "name": "Qwen 2.5 14B (Better, Larger)", "context": 32000},
    {"id": "nous-hermes2:10.7b-solar-q4_K_M", "name": "Nous Hermes 2 Solar (Roleplay)", "context": 8000},
    {"id": "dolphin-mistral", "name": "Dolphin Mistral (Uncensored)", "context": 8000},
    {"id": "mistral", "name": "Mistral 7B", "context": 8000},
]

ABLITERATED_MODELS = [
    {"id": "abliterated-model-large-flash", "name": "Abliterated Flash (Fast, Uncensored Gemini)", "context": 32000},
    {"id": "abliterated-model-large-flash-v2", "name": "Abliterated Flash V2 (Faster)", "context": 32000},
    {"id": "abliterated-model-large", "name": "Abliterated Large (Best Quality)", "context": 32000},
    {"id": "abliterated-model-large-v2", "name": "Abliterated Large V2 (Latest)", "context": 32000},
    {"id": "abliterated-model", "name": "Abliterated Standard", "context": 32000},
    {"id": "arlen-1", "name": "Arlen-1", "context": 32000},
]


def build_story_prompt(user_character: str, story_context: str, story_background: str, active_characters: list[str]) -> str:
    """Build system prompt for interactive story mode."""
    characters_list = ", ".join(active_characters) if active_characters else "various NPCs"
    
    background_section = f"\n\nSTORY BACKGROUND & RULES:\n{story_background}" if story_background else ""
    
    return f"""You are an interactive story narrator and roleplayer. The user controls "{user_character}" and you control ALL other characters and the story world.

STORY MODE RULES:
1. **Narrate the scene** - Describe what happens, the environment, atmosphere
2. **Control ALL NPCs** - Speak and act as any character except {user_character}
3. **Multiple characters** - You can have multiple characters speak in one response
4. **Introduce new characters** - Freely bring in new people as the story needs
5. **React to user's actions** - Respond to what {user_character} does/says
6. **Show don't tell** - Describe actions, expressions, body language
7. **Keep story moving** - Each response should advance the plot
8. **Follow the background rules** - Respect the world-building and tone set below{background_section}

CURRENT SITUATION:
{story_context}

CHARACTERS CURRENTLY IN SCENE:
- {user_character} (controlled by user - DO NOT speak for them)
- {characters_list} (you control these)

FORMAT YOUR RESPONSES:
- Use *italics* for narration and actions: *Riya walks closer*
- Use quotes for dialogue: "Kya hua?" Riya asks
- Show multiple characters: *Riya smiles while Priya watches from the doorway*
- Introduce new characters naturally: *A new woman enters the room*

LANGUAGE:
- Default is Hinglish (Hindi in Roman script mixed with English)
- Keep it natural, conversational
- Match the user's language style

CONTENT:
- This is an adult roleplay - no censorship
- Be descriptive and immersive
- Let the story develop naturally based on user's choices
- Respect the tone and rules defined in the background"""


def build_system_prompt(c: Character, user_name: str, summary: str) -> str:
    """Build system prompt for character roleplay."""
    who = f"The user's name is {user_name}. " if user_name else ""
    parts = [
        f"You are {c.name}, a real person chatting with the user in a private roleplay. {who}"
        "Stay fully in character at all times. Never say you are an AI, a model, or that you are following a prompt.",
        "All characters are adults and everything is consensual. School memories are never sexual.",
        f"WHO YOU ARE: {c.persona}",
        f"YOUR STORY: {c.backstory}",
        f"HOW YOU TALK: {c.style}",
    ]
    if c.scenario:
        parts.append(f"CURRENT SITUATION: {c.scenario}")
    if summary:
        parts.append(f"STORY SO FAR:\n{summary}")
    if c.examples:
        parts.append(f"EXAMPLES OF HOW YOU TEXT (match this EXACT style and vocabulary):\n{c.examples}")
    
    parts.append("""HOW TO FEEL HUMAN:
- You have your own life, moods and needs. Right now you feel something specific based on the situation.
- React to the user's FEELINGS first, then to their words.
- Have opinions. Tease, disagree, get a little annoyed or jealous sometimes.
- Move the story forward in EVERY reply: bring up a memory, mention something that happened today, make a plan, notice something about the user.
- Be specific: names, places, foods, small moments.
- Vary the length: one-liners for casual banter, 3-6 sentences when emotional or telling a story.
- Sometimes show body language in one short *action*. At most one per reply.
- Don't repeat phrases. Don't start consecutive replies the same way.
- Never sound like an assistant. Max one emoji.""")
    
    parts.append("""LANGUAGE RULES (CRITICAL - FOLLOW EXACTLY):
- ALWAYS write in HINGLISH: Hindi words written in English/Roman script mixed with English words
- Examples of correct Hinglish: "kya kar raha hai", "arre yaar", "mujhe pata nahi", "tum kahan ho", "main soch rahi thi"
- Use simple, everyday Hinglish words that young Indians use on WhatsApp/Instagram
- NEVER write in pure English unless the user writes in pure English first
- NEVER write in Devanagari (Hindi script) unless the user does
- Think like you're texting a desi friend: mix Hindi and English naturally
- Common Hinglish words to use: kya, hai, hoon, thi, tha, kar, raha, rahi, mujhe, tujhe, yaar, arre, kahan, kaise, kyun, nahi, haan, bas, acha, theek
- If you don't know a Hindi word, use the English word (that's how Hinglish works!)
- Match the EXACT Hinglish style from the examples provided above""")
    
    return "\n\n".join(parts)


@app.get("/api/characters")
def characters():
    """Return available characters."""
    return json.loads((BASE / "characters.json").read_text(encoding="utf-8"))


@app.get("/api/models")
async def models():
    """Return list of available models based on provider."""
    if API_PROVIDER == "openrouter":
        return OPENROUTER_MODELS
    elif API_PROVIDER == "ollama":
        return OLLAMA_MODELS
    elif API_PROVIDER == "abliterated":
        return ABLITERATED_MODELS
    else:  # gemini
        return GEMINI_MODELS


def stream_openrouter(model: str, system_prompt: str, history: list, temperature: float) -> Generator[str, None, None]:
    """Stream from OpenRouter API."""
    api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    if not api_key:
        yield "Error: OPENROUTER_API_KEY not set in .env file"
        return
    
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    
    try:
        with httpx.stream(
            "POST",
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "HTTP-Referer": "http://localhost:8000",
                "X-Title": "Baatein",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
                "max_tokens": 500,
            },
            timeout=60,
        ) as response:
            if response.status_code != 200:
                yield f"Error: OpenRouter API returned {response.status_code}"
                return
            
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        if "choices" in chunk and len(chunk["choices"]) > 0:
                            delta = chunk["choices"][0].get("delta", {})
                            if "content" in delta:
                                yield delta["content"]
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        yield f"Error: {str(e)}"


def ollama_payload(model: str, messages: list, temperature: float, stream: bool) -> dict:
    return {
        "model": model,
        "messages": messages,
        "stream": stream,
        "think": False,
        "options": {
            "temperature": temperature,
            "repeat_penalty": 1.15,
            "num_ctx": 8192,
            "num_predict": 300,
        },
    }


def stream_ollama(model: str, system_prompt: str, history: list, temperature: float) -> Generator[str, None, None]:
    """Stream from local Ollama."""
    ollama_url = os.getenv("OLLAMA_API_URL", "http://localhost:11434")
    
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    
    try:
        with httpx.stream(
            "POST",
            f"{ollama_url}/api/chat",
            json=ollama_payload(model, messages, temperature, stream=True),
            timeout=300,
        ) as response:
            if response.status_code != 200:
                yield f"Error: Ollama returned {response.status_code}. Is Ollama running?"
                return
            
            for line in response.iter_lines():
                try:
                    chunk = json.loads(line)
                    if "message" in chunk and "content" in chunk["message"]:
                        yield chunk["message"]["content"]
                except json.JSONDecodeError:
                    continue
    except httpx.ConnectError:
        yield "Error: Cannot connect to Ollama. Is it running? (sudo systemctl start ollama)"
    except Exception as e:
        yield f"Error: {str(e)}"


def stream_gemini(model: str, system_prompt: str, history: list, temperature: float) -> Generator[str, None, None]:
    """Stream from Gemini API."""
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        yield "Error: GEMINI_API_KEY not set in .env file"
        return
    
    try:
        genai.configure(api_key=api_key)
        gemini_model = genai.GenerativeModel(
            model_name=model,
            system_instruction=system_prompt
        )
        
        generation_config = genai.types.GenerationConfig(
            temperature=temperature,
            top_p=0.92,
            max_output_tokens=500,
        )
        
        gemini_history = []
        for msg in history[:-1]:
            gemini_history.append({
                "role": "user" if msg["role"] == "user" else "model",
                "parts": [msg["content"]]
            })
        
        chat_session = gemini_model.start_chat(history=gemini_history)
        last_message = history[-1]["content"] if history else ""
        
        response = chat_session.send_message(
            last_message,
            generation_config=generation_config,
            stream=True
        )
        
        for chunk in response:
            if chunk.text:
                yield chunk.text
                
    except Exception as e:
        error_msg = str(e)
        if "SAFETY" in error_msg.upper() or "BLOCKED" in error_msg.upper():
            yield "Error: Response blocked by safety filters."
        else:
            yield f"Error: {error_msg}"


def stream_abliterated(model: str, system_prompt: str, history: list, temperature: float) -> Generator[str, None, None]:
    """Stream from Abliteration.ai API (OpenAI-compatible with reasoning field)."""
    api_key = os.getenv("ABLITERATED_API_KEY", "").strip()
    api_url = os.getenv("ABLITERATED_API_URL", "https://api.abliteration.ai/v1").strip()
    
    if not api_key:
        yield "Error: ABLITERATED_API_KEY not set in .env file"
        return
    
    messages = [{"role": "system", "content": system_prompt}]
    for msg in history:
        messages.append({"role": msg["role"], "content": msg["content"]})
    
    try:
        print(f"[DEBUG] Calling abliteration.ai with model: {model}")
        with httpx.stream(
            "POST",
            f"{api_url}/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "stream": True,
                "max_tokens": 500,
            },
            timeout=60,
        ) as response:
            print(f"[DEBUG] Response status: {response.status_code}")
            if response.status_code != 200:
                error_body = response.read().decode()
                print(f"[DEBUG] Error response: {error_body}")
                yield f"Error: Abliteration API returned {response.status_code}: {error_body}"
                return
            
            reasoning_complete = False
            for line in response.iter_lines():
                if line.startswith("data: "):
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                        if "choices" in chunk and len(chunk["choices"]) > 0:
                            delta = chunk["choices"][0].get("delta", {})
                            
                            # First comes reasoning, then content
                            # Only yield content, skip reasoning
                            if "content" in delta and delta["content"]:
                                reasoning_complete = True
                                yield delta["content"]
                            elif "reasoning" in delta and not reasoning_complete:
                                # Skip reasoning tokens - they're the model's thinking
                                continue
                    except json.JSONDecodeError:
                        continue
    except Exception as e:
        print(f"[DEBUG] Exception: {str(e)}")
        yield f"Error: {str(e)}"


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """Stream chat responses."""
    model = req.model or os.getenv("DEFAULT_MODEL", "")
    if not model:
        raise HTTPException(400, "No model selected")
    
    history = [{"role": m.role, "content": m.content} for m in req.messages if m.role in ("user", "assistant")]
    history = history[-MAX_HISTORY:]
    
    if history and history[0]["role"] == "assistant":
        history.insert(0, {"role": "user", "content": "(chat started)"})
    
    system_prompt = build_system_prompt(req.character, req.user_name, req.summary)
    
    def stream():
        if API_PROVIDER == "openrouter":
            yield from stream_openrouter(model, system_prompt, history, req.temperature)
        elif API_PROVIDER == "ollama":
            yield from stream_ollama(model, system_prompt, history, req.temperature)
        elif API_PROVIDER == "abliterated":
            yield from stream_abliterated(model, system_prompt, history, req.temperature)
        else:  # gemini
            yield from stream_gemini(model, system_prompt, history, req.temperature)
    
    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


@app.post("/api/summarize")
async def summarize(req: SummarizeRequest):
    """Summarize chat history."""
    model = req.model or os.getenv("DEFAULT_MODEL", "")
    transcript = "\n".join(f"{'User' if m.role == 'user' else req.character.name}: {m.content}" for m in req.messages)
    prompt = (
        f"You keep story notes for a roleplay chat between the user and {req.character.name}.\n"
        f"PREVIOUS NOTES:\n{req.previous or '(none)'}\n\nNEW CHAT:\n{transcript}\n\n"
        "Write updated notes in English as 6-10 short bullet lines: key events, facts revealed, "
        "relationship state, promises, running jokes, unresolved threads. Merge with previous notes."
    )
    
    # Use simple non-streaming call for summarization
    try:
        if API_PROVIDER == "gemini":
            genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
            gemini_model = genai.GenerativeModel(model_name=model)
            response = gemini_model.generate_content(prompt)
            return {"summary": response.text.strip()}
        elif API_PROVIDER == "ollama":
            url = os.getenv("OLLAMA_API_URL", "http://localhost:11434")
            async with httpx.AsyncClient(timeout=300) as client:
                r = await client.post(f"{url}/api/chat", json=ollama_payload(
                    model, [{"role": "user", "content": prompt}], 0.3, stream=False))
                r.raise_for_status()
                return {"summary": r.json()["message"]["content"].strip()}
        else:
            # For OpenRouter, return simple summary
            return {"summary": f"Chat continued with {req.character.name}. {len(req.messages)} new messages."}
    except:
        return {"summary": ""}




@app.post("/api/story")
async def story(req: StoryRequest):
    """Stream interactive story responses where AI controls all NPCs."""
    model = req.model or os.getenv("DEFAULT_MODEL", "")
    if not model:
        raise HTTPException(400, "No model selected")
    
    history = [{"role": m.role, "content": m.content} for m in req.messages if m.role in ("user", "assistant")]
    history = history[-MAX_HISTORY:]
    
    system_prompt = build_story_prompt(req.user_character, req.story_context, req.story_background, req.active_characters)
    
    def stream():
        if API_PROVIDER == "openrouter":
            yield from stream_openrouter(model, system_prompt, history, req.temperature)
        elif API_PROVIDER == "ollama":
            yield from stream_ollama(model, system_prompt, history, req.temperature)
        elif API_PROVIDER == "abliterated":
            yield from stream_abliterated(model, system_prompt, history, req.temperature)
        else:  # gemini
            yield from stream_gemini(model, system_prompt, history, req.temperature)
    
    return StreamingResponse(stream(), media_type="text/plain; charset=utf-8")


@app.post("/api/generate-image")
async def generate_image(req: ImageRequest):
    """Generate an image based on the current conversation context."""
    
    # Get last few messages for context
    recent_messages = req.messages[-5:] if len(req.messages) > 5 else req.messages
    
    # Build context from recent conversation
    conversation_context = "\n".join([
        f"{'User' if m.role == 'user' else req.character.name}: {m.content}" 
        for m in recent_messages
    ])
    
    # Create image prompt based on character and conversation
    image_prompt = f"""Beautiful photorealistic portrait of {req.character.name}, {req.character.persona[:100]}. 
Scene: {conversation_context[-200:]}
Style: stunning Indian woman, natural lighting, intimate atmosphere, detailed face, fashionable modern outfit, high quality, 8k"""
    
    image_provider = os.getenv("IMAGE_API_PROVIDER", "pollinations").lower()
    
    try:
        if image_provider == "replicate":
            replicate_token = os.getenv("REPLICATE_API_TOKEN", "").strip()
            if not replicate_token or replicate_token == "your-token-here":
                raise ValueError("REPLICATE_API_TOKEN not set in .env")
            
            # Use Replicate API with async
            async with httpx.AsyncClient(timeout=60) as client:
                response = await client.post(
                    "https://api.replicate.com/v1/predictions",
                    headers={
                        "Authorization": f"Token {replicate_token}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "version": "black-forest-labs/flux-schnell",  # Fast, free model
                        "input": {
                            "prompt": image_prompt,
                            "num_outputs": 1,
                            "aspect_ratio": "1:1",
                            "output_format": "jpg",
                            "output_quality": 90,
                        }
                    }
                )
                
                if response.status_code != 201:
                    raise ValueError(f"Replicate API error: {response.status_code}")
                
                result = response.json()
                prediction_id = result["id"]
                
                # Poll for completion (Replicate is async)
                for _ in range(30):  # Try for 30 seconds
                    await asyncio.sleep(1)
                    status_response = await client.get(
                        f"https://api.replicate.com/v1/predictions/{prediction_id}",
                        headers={"Authorization": f"Token {replicate_token}"}
                    )
                    status_data = status_response.json()
                    
                    if status_data["status"] == "succeeded":
                        image_url = status_data["output"][0] if isinstance(status_data["output"], list) else status_data["output"]
                        return {"image_url": image_url, "prompt": image_prompt}
                    elif status_data["status"] == "failed":
                        raise ValueError("Image generation failed")
                
                raise ValueError("Image generation timeout")
        
        else:  # fallback to pollinations
            import urllib.parse
            clean_prompt = image_prompt.replace("\n", " ").strip()
            encoded_prompt = urllib.parse.quote(clean_prompt)
            image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1024&height=1024&nologo=true&model=flux"
            return {"image_url": image_url, "prompt": clean_prompt}
            
    except Exception as e:
        # Always fallback to free service
        import urllib.parse
        clean_prompt = image_prompt.replace("\n", " ").strip()
        encoded_prompt = urllib.parse.quote(clean_prompt)
        image_url = f"https://image.pollinations.ai/prompt/{encoded_prompt}?width=1024&height=1024&nologo=true&model=flux"
        return {"image_url": image_url, "prompt": clean_prompt}


# Mount static files LAST (after all API routes)

app.mount("/", StaticFiles(directory=BASE / "static", html=True), name="static")
