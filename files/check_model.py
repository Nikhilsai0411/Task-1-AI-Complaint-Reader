"""Check that the AI model works on this laptop: python check_model.py

Needs nothing installed except Ollama. It also shows the simplest way to call the model.
"""
import json
import sys
import time
import urllib.error
import urllib.request

URL = "http://127.0.0.1:11434/api/generate"
MODEL = "qwen2.5:3b"


def main():
    body = json.dumps({"model": MODEL, "prompt": "Reply with the single word: ready", "stream": False}).encode()
    request = urllib.request.Request(URL, body, {"Content-Type": "application/json"})
    began = time.perf_counter()
    try:
        with urllib.request.urlopen(request, timeout=180) as reply:
            answer = json.load(reply)["response"]
    except urllib.error.HTTPError as error:
        sys.exit(f"Ollama is running but gave an error: {error.read().decode()}\nTry: ollama pull {MODEL}")
    except (urllib.error.URLError, TimeoutError) as error:
        sys.exit(f"Could not reach Ollama: {error}\nInstall it from https://ollama.com and start it.")
    print(f"The model replied {answer.strip()!r} in {time.perf_counter() - began:.1f} seconds. You are ready to start.")


if __name__ == "__main__":
    main()
