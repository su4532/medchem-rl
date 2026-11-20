# Qwen chat playground

A local, streaming chat UI for the course's free
`internal/Qwen3.6-35B-A3B` model at the Allen School llmproxy.

From the project root:

```sh
python3 llmproxy_chat/server.py --port 8790
```

Open <http://127.0.0.1:8790>. If dependencies are missing, install the packages
listed in `requirements.txt` into your chosen Python environment.

The server reads the existing project-root `llmproxy-key` file, or the
`LLMPROXY_API_KEY` environment variable. The key is never sent to the browser.
The server binds to loopback, checks the Host and Origin, and requires a
per-process request token. It accepts only the named free model and does not
retry requests or fall back to paid models. Prompts are sent to the school
proxy; the interface itself runs on your Mac.

- **Show thinking** reveals the `reasoning_content` / `reasoning` text returned
  by Qwen, including while it streams. This is a display switch, not a way to
  disable the model's reasoning. The proxy rejected `enable_thinking` during
  the initial latency test, so that option is not sent.
- **Settings** controls the output limit (8,192 by default), temperature, and
  system prompt. Output limits include reasoning. The 1,024-token latency
  probes ran out of tokens before producing a final answer.
- **Stop** closes the stream and its upstream request, retaining partial text.
- Conversations, including returned reasoning, are saved in this browser's
  local storage. User and assistant answer text are replayed on later turns;
  reasoning is not replayed. No chat history is written by the Python server.
- Export a conversation as JSON from Settings. Delete a saved conversation
  with its sidebar × button. New conversation: Cmd/Ctrl+K.
- Metrics report elapsed time and output tokens, including reasoning. This
  small playground is intended for interactive course-project use, with one
  active generation at a time and up to 100 messages per API request.

Validation (offline, no model calls):

```sh
python3 -m unittest discover -s llmproxy_chat/tests -v
node --check llmproxy_chat/web/app.js
```
