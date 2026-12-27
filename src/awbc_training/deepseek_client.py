"""One stateless Chat Completions request per episode."""

import base64
import json
import os

MAX_IMAGES = 600
MAX_BYTES = 48 * 2**20


class TooLarge(ValueError):
    pass


def build_request(config, prompt, pairs):
    if len(pairs) > MAX_IMAGES:
        raise TooLarge(f"{len(pairs)} images exceed {MAX_IMAGES}")
    content = [{"type": "text", "text": prompt}]
    body = dict(model=config["model"], max_tokens=config["max_tokens"],
                response_format={"type": "json_object"}, messages=[dict(role="user", content=content)])
    size = len(serialize(body))
    for index, path in pairs:
        label = {"type": "text", "text": f"Frame {index:06d}"}
        encoded = base64.b64encode(path.read_bytes()).decode("ascii")
        image = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}
        size += 2 + len(serialize(label)) + len(serialize(image))
        if size > MAX_BYTES:
            raise TooLarge(f"Request exceeds 48 MiB at frame {index}")
        content.extend([label, image])
    payload = serialize(body)
    if len(payload) > MAX_BYTES:
        raise TooLarge("Request exceeds 48 MiB")
    return body, payload


def serialize(body):
    return json.dumps(body, ensure_ascii=False, separators=(",", ":"), allow_nan=False).encode()


def check_size(request):
    if len(request.content) > MAX_BYTES:
        raise TooLarge("SDK request exceeds 48 MiB")


def connect(config):
    from openai import DefaultHttpxClient, OpenAI

    return OpenAI(api_key=os.environ[config["api_key_env"]], base_url=config["base_url"],
                  timeout=config["timeout_seconds"], max_retries=0,
                  http_client=DefaultHttpxClient(event_hooks={"request": [check_size]}))


def complete(client, body):
    choice = client.chat.completions.create(**body).choices[0]
    if choice.finish_reason != "stop":
        raise ValueError("Incomplete response")
    return json.loads(choice.message.content)
