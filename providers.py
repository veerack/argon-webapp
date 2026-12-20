"""Free routes, quota-limited accounts and local OpenAI-compatible servers."""
import json
import os
import re
from pathlib import Path

import httpx

# Only these endpoints receive credentials. Never follow redirects with a key.
PROVIDERS = {
    "openrouter": ("OpenRouter", "Free routes", "https://openrouter.ai/api/v1", "https://openrouter.ai/keys"),
    "aihubmix": ("AIHubMix", "Free routes", "https://aihubmix.com/v1", "https://aihubmix.com/models/free"),
    "requesty": ("Requesty", "Free routes", "https://router.requesty.ai/v1", "https://app.requesty.ai"),
    "vercel": ("Vercel AI Gateway", "Zero token price", "https://ai-gateway.vercel.sh/v1", "https://vercel.com/ai-gateway"),
    "zai": ("Z.ai", "Free Flash", "https://api.z.ai/api/paas/v4", "https://z.ai/manage-apikey/apikey-list"),
    "groq": ("Groq", "Free tier", "https://api.groq.com/openai/v1", "https://console.groq.com/keys"),
    "cloudflare": ("Cloudflare Workers AI", "Daily quota", "https://api.cloudflare.com/client/v4/accounts/{account}/ai/v1", "https://dash.cloudflare.com/"),
    "sambanova": ("SambaNova", "Free preview", "https://api.sambanova.ai/v1", "https://cloud.sambanova.ai/"),
    "cerebras": ("Cerebras", "Free trial", "https://api.cerebras.ai/v1", "https://cloud.cerebras.ai/"),
    "cohere": ("Cohere", "Trial key", "https://api.cohere.ai/compatibility/v1", "https://dashboard.cohere.com/api-keys"),
    "nvidia": ("NVIDIA NIM", "Developer evaluation", "https://integrate.api.nvidia.com/v1", "https://build.nvidia.com/"),
    "poolside": ("Poolside", "Limited promotion", "https://inference.poolside.ai/v1", "https://poolside.ai/models"),
    "ollama": ("Ollama", "Local", "http://127.0.0.1:11434/v1", "https://ollama.com/download"),
    "lmstudio": ("LM Studio", "Local", "http://127.0.0.1:1234/v1", "https://lmstudio.ai/"),
}
LOCAL = {"ollama", "lmstudio"}
DISCOVER = LOCAL | {"openrouter", "aihubmix", "requesty", "vercel"}
models = json.loads(Path(__file__).with_name("provider_models.json").read_text(encoding="utf8"))
sessions = {}


def credentials(pid):
    return sessions.get(pid, (os.getenv(pid.upper() + "_API_KEY", ""),
                              os.getenv("CLOUDFLARE_ACCOUNT_ID", "") if pid == "cloudflare" else ""))


def configure(pid, key, account):
    if not key:
        sessions.pop(pid, None)
        return
    if not re.fullmatch(r"[!-~]{1,2048}", key):
        raise ValueError("Check your API key for spaces or invalid characters.")
    if pid == "cloudflare" and not re.fullmatch(r"[a-fA-F0-9]{32}", account):
        raise ValueError("Enter your 32-character Cloudflare account ID.")
    sessions[pid] = key, account


def catalog():
    rows = []
    for pid, (name, tier, _, link) in PROVIDERS.items():
        key, account = credentials(pid)
        ready = bool(key) and (pid != "cloudflare" or bool(re.fullmatch(r"[a-fA-F0-9]{32}", account)))
        rows.append(dict(id=pid, name=name, tier=tier, link=link, models=models[pid],
                         ready=ready or pid in LOCAL, session=pid in sessions,
                         local=pid in LOCAL, refresh=pid in DISCOVER))
    return rows


def eligible(pid, item):
    mid = item.get("id", "")
    if not re.fullmatch(r"[A-Za-z0-9@~_./:+-]{1,180}", mid):
        return False
    if re.search(r"embed|rerank|whisper|toolcall|guard|contributor|tts|:cloud|-cloud", mid, re.I):
        return False
    if pid in LOCAL:
        return not item.get("remote_host") and not item.get("remote_model")
    if pid == "openrouter":
        return mid == "openrouter/free" or mid.endswith(":free")
    if pid == "aihubmix":
        return mid.endswith(("-free", ":free")) and not mid.startswith("coding-")
    if pid == "requesty":
        return item.get("api") == "chat" and item.get("input_price") == item.get("output_price") == 0
    if pid == "vercel":
        price = item.get("pricing") or {}
        return item.get("type") == "language" and str(price.get("input")) == str(price.get("output")) == "0"
    return False


def refresh(pid):
    url = PROVIDERS[pid][2]
    if pid not in DISCOVER:
        raise ValueError("No public catalog available.")
    url = "http://127.0.0.1:11434/api/tags" if pid == "ollama" else url + "/models"
    try:
        result = httpx.get(url, timeout=8, trust_env=False).raise_for_status().json()
        items = result["models" if pid == "ollama" else "data"]
        if pid == "ollama":
            for item in items:
                item["id"] = item["name"]
        found = sorted({item["id"] for item in items if eligible(pid, item)})
    except (httpx.HTTPError, ValueError, KeyError, TypeError, AttributeError):
        raise ValueError("Catalog unavailable. Check the provider or start the local server.") from None
    if not found and pid not in LOCAL:
        raise ValueError("No matching routes returned. Previous list retained.")
    models[pid] = found


def stream(pid, mid, contents, stopped):
    name, _, base, _ = PROVIDERS[pid]
    key, account = credentials(pid)
    # These catalogs include paid IDs without any free suffix. Recheck before use.
    if pid in {"vercel", "requesty"}:
        refresh(pid)
    if mid not in models[pid]:
        raise ValueError("Model unavailable. Refresh the list and choose another model.")
    if not key and pid not in LOCAL:
        raise ValueError(f"Add a {name} key in Models first.")
    if pid == "cloudflare" and not re.fullmatch(r"[a-fA-F0-9]{32}", account):
        raise ValueError("Check your Cloudflare account ID.")
    messages = []
    for msg in contents:
        if any(part.text is None for part in msg.parts):
            raise ValueError("This route supports text files only. Start a new chat for other attachments.")
        messages.append({"role": "assistant" if msg.role == "model" else "user",
                         "content": "".join(part.text for part in msg.parts)})
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    payload = {"model": mid, "messages": messages, "stream": True}
    received = False
    try:
        with httpx.stream("POST", base.format(account=account) + "/chat/completions",
                          headers=headers, json=payload, timeout=90, trust_env=False) as response:
            if response.status_code != 200:
                reason = {400: "Check model support and context size.", 401: "Check the API key.",
                          402: "Free allowance unavailable.", 403: "Check account and model access.",
                          404: "Model unavailable.", 429: "Quota reached. Try later."}
                raise ValueError(f"{name} HTTP {response.status_code}. " +
                                 reason.get(response.status_code, "Try again later."))
            for line in response.iter_lines():
                if stopped():
                    return
                if not line.startswith("data:"):
                    continue
                raw = line[5:].strip()
                if raw == "[DONE]":
                    break
                event = json.loads(raw)
                if event.get("error"):
                    raise ValueError(f"{name} stopped the stream. Check access and quota.")
                for choice in event.get("choices") or []:
                    text = (choice.get("delta") or {}).get("content")
                    if isinstance(text, str) and text:
                        received = True
                        yield text
                    if choice.get("finish_reason") == "length":
                        yield "\n\n[Output limit reached.]"
    except (httpx.HTTPError, json.JSONDecodeError, TypeError, AttributeError):
        raise ValueError(f"{name} connection or stream failed. Check service availability.") from None
    if not received and not stopped():
        raise ValueError(f"{name} returned no text. Try another chat model.")
