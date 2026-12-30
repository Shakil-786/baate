# बातें (Baatein) - Hinglish Roleplay Chat App

An interactive chat application with **Character Roleplay** and **Interactive Story Mode** powered by AI. Features Hinglish support, image generation, and seamless mode switching.

## Features

🎭 **Character Roleplay Mode**
- Pre-defined characters with distinct personalities
- Create custom characters
- Natural Hinglish conversations
- Context-aware responses

📖 **Interactive Story Mode**
- Control your character while AI controls all NPCs
- Set detailed background and world-building rules
- Dynamic character introduction
- Seamless switching between Story and Chat modes

🖼️ **AI Image Generation**
- Generate scene images based on conversation context
- Powered by Replicate (Flux Schnell) or Pollinations

🌙 **Dark/Light Theme**
- System preference detection
- Manual theme switching

## Tech Stack

- **Backend:** FastAPI (Python)
- **Frontend:** Vanilla JavaScript
- **AI Models:** Abliteration.ai, Gemini, OpenRouter, Ollama
- **Image Generation:** Replicate API, Pollinations

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Shakil-786/baatein.git
cd baatein
```

### 2. Install dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure environment variables
```bash
cp .env.example .env
# Edit .env with your API keys
```

### 4. Run the application
```bash
uvicorn main:app --reload --port 8000
```

Visit: http://localhost:8000

## Environment Variables

```env
# API Provider (choose one): abliterated, gemini, openrouter, ollama
API_PROVIDER=abliterated

# Abliterated API (Recommended for uncensored roleplay)
ABLITERATED_API_KEY=your_key_here
ABLITERATED_API_URL=https://api.abliteration.ai/v1
DEFAULT_MODEL=abliterated-model-large-flash

# Image Generation
IMAGE_API_PROVIDER=replicate
REPLICATE_API_TOKEN=your_token_here
```

**Get API Keys:**
- Abliteration.ai: https://abliteration.ai/console/api-keys
- Replicate: https://replicate.com/account/api-tokens
- Gemini: https://aistudio.google.com/app/apikey
- OpenRouter: https://openrouter.ai/keys

## Deployment

### Deploy to Render.com

1. Push to GitHub (this repo)

2. Go to [Render Dashboard](https://dashboard.render.com/)

3. Click **"New +"** → **"Web Service"**

4. Connect your GitHub repository

5. Configure:
   - **Name:** baatein
   - **Environment:** Python 3
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn main:app --host 0.0.0.0 --port $PORT`

6. Add Environment Variables:
   ```
   API_PROVIDER=abliterated
   ABLITERATED_API_KEY=your_key
   ABLITERATED_API_URL=https://api.abliteration.ai/v1
   DEFAULT_MODEL=abliterated-model-large-flash
   IMAGE_API_PROVIDER=replicate
   REPLICATE_API_TOKEN=your_token
   ```

7. Click **"Create Web Service"**

### Deploy to Railway.app

1. Push to GitHub

2. Go to [Railway](https://railway.app/)

3. Click **"New Project"** → **"Deploy from GitHub repo"**

4. Select your repository

5. Add environment variables in Settings

6. Railway will auto-detect Python and deploy!

### Deploy to Fly.io

1. Install Fly CLI:
   ```bash
   curl -L https://fly.io/install.sh | sh
   ```

2. Deploy:
   ```bash
   fly launch
   fly secrets set API_PROVIDER=abliterated
   fly secrets set ABLITERATED_API_KEY=your-key-here
   fly secrets set DEFAULT_MODEL=abliterated-model-large-flash
   fly secrets set IMAGE_API_PROVIDER=replicate
   fly secrets set REPLICATE_API_TOKEN=your-token-here
   fly deploy
   ```

## Usage

### Chat Mode
1. Select a character from the sidebar
2. Start chatting in Hinglish
3. Click 🖼️ to generate scene images
4. Switch to Story Mode anytime

### Story Mode
1. Click **"📖 Story Mode"**
2. Fill in:
   - Your character name
   - Story background & rules
   - Initial situation
   - Starting AI-controlled characters
3. Start Story and interact!
4. Switch to Chat Mode to continue as 1-on-1 roleplay

## Project Structure

```
baatein/
├── main.py              # FastAPI backend
├── requirements.txt     # Python dependencies
├── characters.json      # Pre-defined characters
├── static/
│   ├── index.html      # Chat Mode UI
│   └── story.html      # Story Mode UI
├── .env.example        # Environment template
├── Procfile           # Deployment config
├── Dockerfile         # Docker config
└── README.md
```

## Available Models

**Abliteration.ai (Recommended):**
- abliterated-model-large-flash (default)
- abliterated-model-thinking
- Other uncensored models

**Gemini:**
- gemini-2.0-flash-exp
- gemini-1.5-flash
- gemini-1.5-pro

**OpenRouter:**
- Multiple providers and models

**Ollama (Local):**
- dolphin-mistral
- qwen2.5:7b
- Custom models

## Contributing

Pull requests welcome! Please ensure:
- Code follows existing style
- Test locally before PR
- Update README if adding features

## License

MIT License - feel free to use for your projects!

## Support

Issues? Open a GitHub issue or contact [@Shakil-786](https://github.com/Shakil-786)
