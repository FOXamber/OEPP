"""Run the six-frame MLLM evaluation against an official hosted API."""

import argparse
import base64
import http.client
import json
import os
import sys
from collections import Counter
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import HTTPRedirectHandler, Request, build_opener

from ._protocol import (
    PROMPTS,
    load_manifest,
    load_pools,
    parse_numbered_actions,
    protocol_arguments,
    validate_protocol,
)

_KEY_ENV = {
    "openai": "OPENAI_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}
_CHAT_URLS = {
    "openai": "https://api.openai.com/v1/chat/completions",
    "openrouter": "https://openrouter.ai/api/v1/chat/completions",
}
_IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, *_args, **_kwargs):
        return None


class _RequestFailure(Exception):
    pass


class _FrameFailure(Exception):
    pass


def _image(root, relative, gemini):
    try:
        path = (root / relative).resolve()
        if not path.is_relative_to(root):
            raise _FrameFailure("frame_outside_root")
        mime = _IMAGE_TYPES.get(path.suffix.lower())
        if mime is None:
            raise _FrameFailure("unsupported_image_type")
        if not path.is_file():
            raise _FrameFailure("frame_unavailable")
        data = base64.b64encode(path.read_bytes()).decode("ascii")
    except (OSError, RuntimeError):
        raise _FrameFailure("frame_unavailable") from None
    if not data:
        raise _FrameFailure("frame_unavailable")
    if gemini:
        return {"inlineData": {"mimeType": mime, "data": data}}
    return {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{data}", "detail": "auto"}}


def _body(args, sample, root, prompt, candidates):
    gemini = args.provider == "gemini"
    variables = {"T": sample["T"], "candidate_action_list": ",".join(candidates)}
    system = "\n\n".join(text.format(**variables) for text in prompt["system_messages"])
    content = []
    for label, field in (("user_start", "start_images"), ("user_end", "end_images")):
        text = prompt[label].format(**variables)
        content.append({"text": text} if gemini else {"type": "text", "text": text})
        content.extend(_image(root, name, gemini) for name in sample[field])
    text = prompt["user_output"].format(**variables)
    content.append({"text": text} if gemini else {"type": "text", "text": text})

    if gemini:
        config = {"maxOutputTokens": args.max_tokens}
        if args.temperature is not None:
            config["temperature"] = args.temperature
        return {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": content}],
            "generationConfig": config,
        }

    limit = "max_completion_tokens" if args.provider == "openai" else "max_tokens"
    payload = {
        "model": args.model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": content}],
        limit: args.max_tokens,
    }
    if args.temperature is not None:
        payload["temperature"] = args.temperature
    if args.openrouter_route:
        payload["provider"] = {
            "order": [args.openrouter_route],
            "only": [args.openrouter_route],
            "allow_fallbacks": False,
            "require_parameters": True,
        }
    if args.disable_reasoning:
        payload["reasoning"] = {"enabled": False}
    return payload


def _answer(opener, url, headers, payload, gemini, timeout):
    request = Request(url, json.dumps(payload, ensure_ascii=False).encode("utf-8"), headers)
    try:
        with opener.open(request, timeout=timeout) as response:
            result = json.load(response)
    except HTTPError as error:
        error.close()
        raise _RequestFailure(f"http_{error.code}") from None
    except (URLError, OSError, http.client.HTTPException):
        raise _RequestFailure("transport_error") from None
    except ValueError:
        raise _RequestFailure("invalid_provider_response") from None

    if isinstance(result, dict) and result.get("error"):
        raise _RequestFailure("upstream_error")
    try:
        if gemini:
            parts = result["candidates"][0]["content"]["parts"]
            return "".join(part.get("text", "") for part in parts if not part.get("thought"))
        choice = result["choices"][0]
        if choice.get("error") or choice.get("finish_reason") == "error":
            raise _RequestFailure("upstream_error")
        content = choice["message"]["content"]
        if content is None:
            return ""
        if isinstance(content, str):
            return content
    except (AttributeError, IndexError, KeyError, TypeError):
        pass
    raise _RequestFailure("invalid_provider_response")


def _run(args, key):
    samples = load_manifest(args.manifest)
    if args.limit is not None:
        samples = samples[:args.limit]
    if args.output.exists() or args.output.is_symlink():
        raise ValueError("--output already exists; choose a new prediction file")
    root = args.frames_root.resolve()
    if not root.is_dir():
        raise ValueError("--frames-root must be an existing directory")
    pools = load_pools(args.protocol, args.pool_mode, samples)

    def read_prompt(name):
        return json.loads((PROMPTS / f"{name}.json").read_text(encoding="utf-8"))

    if args.protocol == "paired":
        paired = read_prompt("paired")
        prompts = {"base": paired, "novel": paired}
    else:
        prompts = {"base": read_prompt("table_v"), "novel": read_prompt("table_v_novel")}

    gemini = args.provider == "gemini"
    headers = {"Content-Type": "application/json"}
    if gemini:
        model = quote(args.model.removeprefix("models/"), safe="")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        headers["x-goog-api-key"] = key
    else:
        url = _CHAT_URLS[args.provider]
        headers["Authorization"] = f"Bearer {key}"
    opener = build_opener(_NoRedirect())

    counts = Counter()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        for sample in samples:
            row = {"sample_id": sample["sample_id"], "action_texts": None}
            horizon, split = sample["T"], sample["split"]
            try:
                text = _answer(
                    opener, url, headers,
                    _body(args, sample, root, prompts[split], pools[horizon, split]),
                    gemini, args.timeout,
                )
            except _FrameFailure as error:
                row.update(status="frame_failure", error=str(error))
            except _RequestFailure as error:
                row.update(status="api_failure", error=str(error))
            else:
                actions = parse_numbered_actions(text, horizon)
                row.update(action_texts=actions, status="ok" if actions is not None else "parse_failure")
            output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            counts[row["status"]] += 1
    print(json.dumps(dict(counts), sort_keys=True), file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    protocol_arguments(parser)
    parser.add_argument("--frames-root", type=Path, required=True)
    parser.add_argument("--provider", choices=tuple(_KEY_ENV), required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True, help="New prediction JSONL file")
    parser.add_argument("--limit", type=int, help="Evaluate only the first N rows, for a paid smoke test")
    parser.add_argument("--timeout", type=int, default=120, help="Per-request timeout in seconds")
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--temperature", type=float, help="Omit to use the model default")
    parser.add_argument("--openrouter-route", help="Require this OpenRouter provider endpoint slug")
    parser.add_argument("--disable-reasoning", action="store_true", help="Disable OpenRouter reasoning")
    args = parser.parse_args()
    validate_protocol(parser, args)
    if args.provider != "openrouter" and (args.openrouter_route is not None or args.disable_reasoning):
        parser.error("--openrouter-route and --disable-reasoning require --provider openrouter")
    if (not args.model.strip() or args.model == "models/"
            or (args.openrouter_route is not None and not args.openrouter_route.strip())):
        parser.error("--model and --openrouter-route cannot be empty")
    if min(args.timeout, args.max_tokens) < 1 or (args.limit is not None and args.limit < 1):
        parser.error("--timeout, --max-tokens and --limit must be positive")
    if args.temperature is not None and not 0 <= args.temperature <= 2:
        parser.error("--temperature must be between 0 and 2")
    env = _KEY_ENV[args.provider]
    key = os.environ.get(env, "").strip()
    if not key or not key.isascii() or not key.isprintable() or any(char.isspace() for char in key):
        parser.error(f"Set {env} to a valid API key")
    try:
        _run(args, key)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
