# Gemini 4 Studio

A local web application for running Google DeepMind's **Gemini 4 Carbon**, **Gemini 4 Neon**, **Gemini 4 Hydrogen**, and **Gemini 3.8 Flash** via Google Cloud Vertex AI (Gemini Enterprise Agent Platform) using the unified `google-genai` SDK (`>=3.0.0`).

Includes real-time streaming of thinking tokens (`low`, `medium`, `high`, `xhigh`, or `minimal` on Flash), encrypted `thought_signature` preservation across multi-turn tool calls, local file editing tools, integrated workspace terminal execution, clipboard screenshot pasting (<kbd>Ctrl</kbd> + <kbd>V</kbd>), and dynamic workspace folder configuration.

---

> [!CAUTION]
> ### Cloud Credits & Usage Warning
> This application connects directly to Google Cloud Vertex AI using your credentials. Deep reasoning tokens, large code context windows, and autonomous multi-step tool executions consume Google Cloud billing credits and API quotas.
>
> **Unmonitored usage can result in high costs.**
>
> - **Monitor Regularly**: Always check your remaining credits and live charges frequently in the [Google Cloud Billing Console](https://console.cloud.google.com/billing) (or click the **Credits** link in the app's bottom-left sidebar) to make sure you do not exceed what you have.
> - **Set Budget Alerts**: It is strongly recommended to set up [Billing Budget Alerts](https://cloud.google.com/billing/docs/how-to/budgets) in Google Cloud to automatically notify you before your credits run out or unexpected charges occur.

---

## Prerequisites

1. **Python 3.11 or higher**: [python.org/downloads](https://www.python.org/downloads/) (required by `google-genai >= 3.0.0`)
2. **Google Cloud Account**:
   - New accounts receive **$300 in free credits** via [Google Cloud Free Tier](https://cloud.google.com/free).
3. **Google Cloud CLI (`gcloud`)**:
   - Install the CLI from [cloud.google.com/sdk/docs/install](https://cloud.google.com/sdk/docs/install).

---

## Quick Start Guide

### Step 1: Clone the Repository

```bash
git clone https://github.com/veerack/argon-webapp.git
cd argon-webapp
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Google Cloud Setup & Authentication

1. Open the [Google Cloud Console](https://console.cloud.google.com/).
2. Create a new project (or select an existing one) and copy your **Project ID** (e.g., `my-project-123456`).
3. Enable the **Vertex AI API** for your project:
   👉 **[Enable Vertex AI API](https://console.cloud.google.com/flows/enableapi?apiid=aiplatform.googleapis.com)**
4. In your terminal, authenticate your local machine using Application Default Credentials (ADC):
   ```bash
   gcloud auth application-default login
   ```
   *This opens a browser window to sign in with your Google account. No manual JSON service account keys are required.*

### Step 4: Start the Web App

- **Windows**: Double-click `start.cmd` or run:
  ```cmd
  python server.py
  ```
- **macOS / Linux**: Run:
  ```bash
  python3 server.py
  ```

Open your browser and navigate to:
👉 **`http://localhost:4321`**

---

## Configuring Settings in the UI

When launching for the first time, click the **Settings** button (gear icon) in the bottom-left corner:

1. **AI Provider & Project ID**:
   - Provider: **Vertex AI (Google Cloud)**
   - Project ID: Enter your **Google Cloud Project ID** (from Step 3).
   - Location: `global` (default) or `us-central1`.
2. **Workspace Directory**:
   - Enter the absolute path to your project folder (e.g., `C:\Users\username\my-app` on Windows or `/home/username/my-app` on Linux/macOS).
   - The UI validates the folder in real time to verify the path exists.
   - Argon and Carbon will have direct autonomous access to inspect, read, search, and edit files inside this directory.
3. **Save**:
   - Click **Save Settings**. The AI client will initialize immediately.

---

## Features

- **Gemini 4 Carbon**: Deep reasoning, architecture, and security auditing model (`low`, `medium`, `high` thinking levels). (Legacy `gemini-4-argon` chats automatically route to Carbon following Argon's December 15, 2026 deprecation.)
- **Gemini 4 Neon**: Balanced frontier intelligence and enterprise scale (`low`, `medium`, `high`, `xhigh` thinking levels).
- **Gemini 4 Hydrogen**: High-speed model optimized for everyday coding and agentic execution (`low`, `medium`, `high`, `xhigh` thinking levels).
- **Gemini 3.8 Flash**: High-throughput multimodal workhorse (`minimal`, `low`, `medium`, `high`).
- **Vertex AI Express & ADC Auth**: Authenticate via `gcloud` Application Default Credentials, Vertex AI Express Mode API keys, or Gemini Developer API keys.
- **Live Thinking Stream**: Inspect reasoning steps and duration in real time before responses are synthesized.
- **Autonomous Workspace Tools**:
  - `read_file` - Inspect any file in your project directory.
  - `write_file` - Create new files.
  - `edit_file` - Targeted search-and-replace edits.
  - `list_directory` - Browse folder trees.
  - `search_code` - Fast regex/text grep across project files.
- **Integrated Terminal Drawer**: Run local commands directly inside your configured workspace directory.
- **Clipboard Image Support**: Paste screenshots or images directly with <kbd>Ctrl</kbd> + <kbd>V</kbd> for multimodal analysis.
- **Cloud Billing Link**: The **Credits** button in the sidebar footer opens your Google Cloud Billing dashboard directly to monitor remaining credits and usage.

---

## Local Storage & Privacy

- All conversation history, settings, and workspace preferences are saved locally in the `data/` folder on your machine.
- Requests route directly from your local machine to Google Cloud Vertex AI via the official Google GenAI SDK.
- The `.gitignore` is pre-configured to keep your `data/` folder, credentials, and conversation logs out of version control.

## Free and local chat models

Open the model picker and search by model, provider or tier. Expand a provider to select a route. Use **Manage providers** to add or remove a session key, get a key from the provider, or refresh supported catalogs. Keys are held by this local server until restart and shared by tabs using it. Key status indicates configuration only. The first chat request checks access.

For persistent configuration, set the provider ID in uppercase followed by `_API_KEY` in the server environment or in the existing user file `~/.gemini/.env`. Keep that file private and outside the project. Environment keys become available again when a session override is removed. Cloudflare also requires `CLOUDFLARE_ACCOUNT_ID`.

| Provider ID | Access |
| --- | --- |
| [openrouter](https://openrouter.ai/openrouter/free), [aihubmix](https://aihubmix.com/models/free), [requesty](https://docs.requesty.ai/quickstart), [vercel](https://vercel.com/docs/ai-gateway/pricing) | Free routes or zero token pricing. Refreshable public catalogs. |
| [zai](https://docs.z.ai/guides/overview/pricing) | Free Flash variants |
| [groq](https://console.groq.com/docs/rate-limits), [cloudflare](https://developers.cloudflare.com/workers-ai/platform/pricing/), [sambanova](https://docs.sambanova.ai/docs/en/models/rate-limits) | Free account quotas |
| [cerebras](https://inference-docs.cerebras.ai/support/rate-limits), [cohere](https://docs.cohere.com/v2/docs/rate-limits), [nvidia](https://build.nvidia.com/), [poolside](https://poolside.ai/models) | Trials, evaluation or promotional access. Check eligibility and expiry. |
| [ollama](https://docs.ollama.com/quickstart), [lmstudio](https://lmstudio.ai/docs/developer/openai-compat) | Start a local server with a chat model on port 11434 or 1234 respectively, then refresh. |

The included catalog is a snapshot. Refreshes update the running server only. Provider availability, logging, quotas and prices can change. Use free-only accounts and check provider billing settings before sending requests. Argon cannot enforce a spending limit on a paid key.

These routes stream text and accept text attachments. Recent messages and their text files go to the selected provider, which may use downstream inference partners. Start a new chat to avoid sharing earlier context. Workspace actions, MCP, image attachments and thinking controls remain on the Gemini path. Argon never retries a provider failure against another provider.

Run `python -m unittest test_providers` for offline checks.
