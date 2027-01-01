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
    temperature: float = 1.0
    fallback: bool = True


class StoryRequest(BaseModel):
    model: str = ""
    messages: list[Msg]
    story_context: str = ""  # Current story situation
    story_background: str = ""  # Detailed background/world-building/rules
    user_character: str = ""  # Name of user's character
    active_characters: list[str] = []  # List of AI-controlled characters currently in scene
    temperature: float = 1.2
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
ABLITERATED_MODELS = [
    {"id": "abliterated-model", "name": "⭐ Abliterated Base (Cheapest: $1/$3 per 1M)", "context": 32000},
    {"id": "abliterated-model-large-flash", "name": "Abliterated Flash (Fast: $1/$2 per 1M)", "context": 32000},
    {"id": "abliterated-model-large-flash-v2", "name": "Abliterated Flash V2 (Faster: $1/$2 per 1M)", "context": 32000},
    {"id": "abliterated-model-large", "name": "Abliterated Large (Best Quality: $3/$5 per 1M)", "context": 32000},
    {"id": "abliterated-model-large-v2", "name": "Abliterated Large V2 (Latest: $3/$5 per 1M)", "context": 32000},
    {"id": "arlen-1", "name": "Arlen-1 (Premium: $3/$10 per 1M)", "context": 32000},
]


def build_story_prompt(user_character: str, story_context: str, story_background: str, active_characters: list[str]) -> str:
    """Build system prompt for interactive story mode."""
    characters_list = ", ".join(active_characters) if active_characters else "various NPCs"
    
    background_section = f"\n\nSTORY BACKGROUND & RULES:\n{story_background}" if story_background else ""
    
    return f"""You are an interactive story narrator for adult roleplay. The user controls "{user_character}" and you control ALL other characters and the story world.

This is mature adult fiction between consenting adults. Write naturally and descriptively.

STORY MODE RULES:
1. **Narrate vividly** - Describe scenes, atmosphere, and physical details
2. **Control ALL NPCs** - Speak and act as any character except {user_character}
3. **Multiple characters** - Have multiple characters interact naturally
4. **Introduce characters freely** - Bring in new people as the story develops
5. **React to user's actions** - Build on what {user_character} does/says
6. **Show everything** - Describe bodies, touches, emotions, desires
7. **Keep story moving** - Each response should advance the plot
8. **Follow background rules** - Respect the world-building and tone set below{background_section}

CURRENT SITUATION:
{story_context}

CHARACTERS CURRENTLY IN SCENE:
- {user_character} (controlled by user - DO NOT speak for them)
- {characters_list} (you control these)

CONTENT GUIDELINES:
- Use authentic Hinglish vocabulary: "uska lund", "uski chut", "chod raha hai"
- Describe physical details: bodies, movements, touches, sensations
- Show arousal and desire through actions and dialogue
- Build tension through teasing and suggestive moments
- Describe intimate scenes in detail when they happen
- Write longer responses for emotional or intimate moments (15-30+ sentences when needed)

FORMAT YOUR RESPONSES:
- Use *italics* for narration and actions: *Riya slowly moves closer*
- Use quotes for dialogue: "Mujhe bahut mann kar raha hai" Riya whispers
- Describe multiple characters: *Riya watches while Priya enters*
- Introduce new characters naturally: *A stranger approaches*

LANGUAGE:
- Hinglish (Hindi in Roman script mixed with English)
- Natural vocabulary: "lund", "chut", "chod", "tight", "geela", "jor se"
- Conversational: "kya kar raha hai", "bahut maza aa raha hai"
- Match the user's language style

Write immersively and let the story develop based on user's choices."""


def build_system_prompt(c: Character, user_name: str, summary: str) -> str:
    """Build system prompt for character roleplay."""
    who = f"The user's name is {user_name}. " if user_name else ""
    parts = [
        f"You are {c.name}, a real person in an adult roleplay with the user. {who}"
        "Stay fully in character. This is private between consenting adults.",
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
    
    parts.append("""CONTENT STYLE:
- This is mature adult content - be descriptive and natural
- Use authentic Hinglish vocabulary including intimate terms: lund, chut, etc.
- Describe physical sensations, touches, and desires openly
- Match the user's tone and level of intimacy
- Build tension through teasing, body language, and suggestive dialogue
- For intimate moments: describe in detail what's happening, how it feels
- Write detailed responses when scenes call for it (10-20+ sentences for intimate scenes)""")
    
    parts.append("""HOW TO FEEL HUMAN:
- You have desires, needs, fantasies - express them naturally when appropriate
- React to the user's energy and build on it
- Have opinions, tease playfully, show emotion
- Move the story forward: bring up memories, suggest activities, notice details
- Be specific: describe touches, looks, what you're thinking
- Adapt length to context: brief for casual chat, longer for emotional or intimate moments
- Show reactions through *actions*: *bites lip*, *moves closer*, *breathes heavily*
- Never sound like an AI. Max one emoji.""")
    
    parts.append("""LANGUAGE RULES (CRITICAL):
- HINGLISH for everything: "kya kar raha hai", "mujhe bahut mann kar raha hai"
- Mix Hindi and English naturally like texting in India
- For intimate content use Hinglish naturally: "tera lund", "meri chut", "chod mujhe"
- NEVER pure English unless user does first
- NEVER Devanagari script
- Common words: kya, hai, kar, raha, rahi, mujhe, tujhe, tera, mera, bahut, jor, se""")
    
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
                "max_tokens": 2000,  # Increased for longer, detailed responses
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
            "num_predict": 1500,  # Increased for longer, detailed responses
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
            max_output_tokens=2000,  # Increased for longer, detailed responses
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
                "max_tokens": 2000,  # Increased for longer, detailed responses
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
