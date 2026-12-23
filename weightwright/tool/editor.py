"""``propose``: give an LLM editor the measurements and get edit recipes back.

The editor sees the model's structure, the probe map and, if given, results of earlier recipes. It never sees task
texts, replies or weights. Its reply is only data: recipes are parsed, checked against the tensors and saved; nothing
is run.

Two ways to reach a model, both with the user's own access:

- any OpenAI-compatible chat endpoint (a hosted API, or a local server such as vLLM, Ollama or LM Studio):
  ``WEIGHTWRIGHT_LLM_BASE_URL``, ``WEIGHTWRIGHT_LLM_MODEL`` and, if the server needs one, ``WEIGHTWRIGHT_LLM_API_KEY``;
- Claude through the official ``anthropic`` package (``weightwright[claude]``), with the credentials that package finds.

Without either, ``prompt_only`` returns the prompt for any chat, and ``reply`` reads the answer from a file.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from weightwright.errors import WwError
from weightwright.merge.checkpoint import layer_index
from weightwright.merge.pair import plan_pair
from weightwright.tool.models import open_pair
from weightwright.tool.recipes import Recipe, check_recipe, from_rule

CLAUDE_MODEL = "claude-opus-5-6"
TIMEOUT_S = 900
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,60}$")

PROMPT = """You are the editor of a language model's weights. A base model was fine-tuned. The fine-tune got better at
one thing (the gain) and worse at others (the damage). Combine the two models, without any training, so that the result
keeps the gain and undoes the damage.

An edit sets one scale per tensor: theta = theta_base + alpha * (theta_fine_tune - theta_base). alpha 0 is the base,
alpha 1 the fine-tune. Values between 0 and 1 are normal; -1 to 2 is allowed.

## The model
{model}

## Probe map
Each row switches on only that part of the fine-tune's change and scores fixed reference replies with forward passes.
gain: share of the fine-tune's improvement it brings. damage: share of the fine-tune's loss it brings. Shares do not add
up exactly, because parts interact. The "merge" rows scale every tensor by the same alpha. The map locates effects;
it does not measure accuracy.

{map}
{results}
## Your task
Decide where the gain sits and where the damage sits, and write {count} different recipe(s), best first. Prefer simple
rules with a reason over many fine-tuned numbers: the measurements are noisy. Answer with your reading of the map in a
few sentences, then one JSON block:

```json
{{"recipes": [{{"name": "lowercase-with-dashes", "rationale": "what you expect and why",
  "rule": {{"default": 0.0, "rules": [{{"match": "mlp\\\\.", "layers": [4, 5], "alpha": 1.0}}]}}}}]}}
```

"match" is a regular expression searched in the tensor name, "layers" a list of block numbers; a rule needs at least one
of them. The first rule that fits a tensor decides; "default" is for all others. Every rule must fit some tensor.
"""


def _pct(x: float) -> str:
    return f"{100 * x:.0f} %"


def build_prompt(base: Any, fine_tune: Any, map_data: dict, results: dict | None, count: int) -> str:
    _, rb, _, _ = open_pair(base, fine_tune)
    block = sorted(k.split(".", 2)[2] for k in rb.tensors if layer_index(k) == 0)
    outside = sorted(k for k in rb.tensors if layer_index(k) is None)
    tied = " Embeddings and lm_head are tied." if rb.tie_word_embeddings else ""
    model = (
        f"{rb.config.get('model_type')} with {rb.num_layers} decoder blocks (0 to {rb.num_layers - 1}).{tied}\n"
        f"Tensors of block N are named text:layers.N.<name>, with <name> one of: {', '.join(block)}.\n"
        f"Tensors outside the blocks: {', '.join(outside)}."
    )
    rows = ["| kind | part or recipe | gain | damage |", "|---|---|---|---|"]
    rows += [
        f"| {r['kind']} | {r['name']} | {_pct(r['gain'])} | {_pct(r['damage'])} |" for r in map_data["rows"]
    ]
    own = [r for r in map_data["rows"] if r["kind"] == "recipe"]
    rows += ["", *(f"Rule of {r['name']}: {json.dumps(r['rule'])}" for r in own)] if own else []
    tested = ""
    if results:
        from weightwright.tool.evaluation import report_table

        tested = f"\n## Measured accuracy of earlier models, in %\n{report_table(results)}\n"
    return PROMPT.format(model=model, map="\n".join(rows), results=tested, count=count)


def parse_reply(text: str) -> list[dict]:
    """The recipes in a reply: the last JSON block with a ``recipes`` list."""
    blocks = re.findall(r"```(?:json)?\s*\n(.*?)```", text, re.DOTALL)
    start, end = text.find("{"), text.rfind("}")
    for raw in [*reversed(blocks), text[start : end + 1]]:
        try:
            data = json.loads(raw)
        except ValueError:
            continue
        if isinstance(data, dict) and isinstance(data.get("recipes"), list) and data["recipes"]:
            return data["recipes"]
    raise WwError("the reply holds no JSON block with a 'recipes' list")


def check_reply(text: str, base: Any, fine_tune: Any) -> list[tuple[Recipe, str]]:
    _, rb, _, rf = open_pair(base, fine_tune)
    pair = plan_pair(rb, rf)
    out: list[tuple[Recipe, str]] = []
    for n, item in enumerate(parse_reply(text), 1):
        if not isinstance(item, dict) or not isinstance(item.get("rule"), dict):
            raise WwError(f"recipe {n} has no 'rule' object")
        name = str(item.get("name", ""))
        if not _NAME.match(name) or name in {r.name for r, _ in out}:
            raise WwError(f"recipe {n}: the name must be unique, in lowercase letters, digits and dashes")
        if "ids_file" in json.dumps(item["rule"]):
            raise WwError(f"recipe {n}: 'ids_file' is not allowed in a proposal")
        recipe = from_rule(item["rule"], name)
        check_recipe(recipe, pair, rb)
        out.append((recipe, str(item.get("rationale", ""))))
    return out


def _ask_openai(messages: list[dict], url: str, model: str) -> tuple[str, str]:
    headers = {"Content-Type": "application/json", "User-Agent": "weightwright"}
    if key := os.environ.get("WEIGHTWRIGHT_LLM_API_KEY"):
        headers["Authorization"] = f"Bearer {key}"
    body = json.dumps({"model": model, "messages": messages}).encode()
    request = urllib.request.Request(url.rstrip("/") + "/chat/completions", body, headers)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as r:
            data = json.loads(r.read())
        text = data["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", "replace")[:300]
        raise WwError(
            f"the LLM endpoint answered {exc.code}: {detail}", fix="check the URL, model and key"
        ) from exc
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise WwError(f"no usable answer from {url} ({type(exc).__name__}: {exc})") from exc
    if not isinstance(text, str) or not text:
        raise WwError("the LLM endpoint sent an empty reply")
    return text, str(data.get("model", model))


def _ask_claude(messages: list[dict], model: str) -> tuple[str, str]:
    try:
        import anthropic
    except ImportError as exc:
        raise WwError(
            "the anthropic package is not installed",
            fix='pip install "weightwright[claude] @ git+https://github.com/GokhanCalkap/weightwright"',
        ) from exc
    try:
        with anthropic.Anthropic().messages.stream(
            model=model,
            max_tokens=64000,
            thinking={"type": "adaptive"},
            output_config={"effort": "high"},
            messages=messages,
        ) as stream:
            message = stream.get_final_message()
    except anthropic.AuthenticationError as exc:
        raise WwError(
            "Claude refused the credentials", fix="run `ant auth login` or set ANTHROPIC_API_KEY"
        ) from exc
    except anthropic.APIStatusError as exc:
        raise WwError(f"the Claude API answered {exc.status_code}: {exc.message}") from exc
    except (anthropic.AnthropicError, TypeError) as exc:
        raise WwError(
            f"could not reach Claude: {exc}", fix="run `ant auth login` or set ANTHROPIC_API_KEY"
        ) from exc
    if message.stop_reason != "end_turn":
        raise WwError(f"Claude stopped early ({message.stop_reason}), so there is no complete answer")
    return "".join(b.text for b in message.content if b.type == "text"), message.model


def ask(messages: list[dict], provider: str = "auto", model: str | None = None) -> tuple[str, str]:
    """The reply and the model id the service reports."""
    url = os.environ.get("WEIGHTWRIGHT_LLM_BASE_URL")
    model = model or os.environ.get("WEIGHTWRIGHT_LLM_MODEL")
    if provider == "auto":
        provider = "openai" if url else "claude" if os.environ.get("ANTHROPIC_API_KEY") else ""
    if provider == "openai":
        if not url or not model:
            raise WwError(
                "set WEIGHTWRIGHT_LLM_BASE_URL and WEIGHTWRIGHT_LLM_MODEL", fix="see docs/commands/propose.md"
            )
        return _ask_openai(messages, url, model)
    if provider == "claude":
        return _ask_claude(messages, model or CLAUDE_MODEL)
    raise WwError(
        "no LLM is configured",
        fix="set WEIGHTWRIGHT_LLM_BASE_URL and WEIGHTWRIGHT_LLM_MODEL, or use --provider claude, or work without an "
        "API: --prompt-only and --reply FILE, or `weightwright search`",
    )


def _read_json(path: str | Path, what: str, key: str) -> dict:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise WwError(f"could not read the {what} {path}: {exc}") from exc
    if not isinstance(data, dict) or key not in data:
        raise WwError(f"{path} is not a {what}")
    return data


def propose(
    base: Any,
    fine_tune: Any,
    map_file: str | Path | dict,
    out: str | Path,
    *,
    results: str | Path | None = None,
    count: int = 2,
    provider: str = "auto",
    model: str | None = None,
    retries: int = 2,
    prompt_only: bool = False,
    reply: str | Path | None = None,
) -> dict:
    """Write one recipe file per proposal to the new folder ``out``, with the whole exchange in ``exchange.json``. With
    ``prompt_only`` only ``prompt.md`` is written; with ``reply`` the answer comes from that file, not from an API."""
    folder = Path(out)
    if folder.exists():
        raise WwError(f"{folder} already exists", fix="choose a new folder")
    map_data = map_file if isinstance(map_file, dict) else _read_json(map_file, "probe map", "rows")
    measured = None if results is None else _read_json(results, "results.json of evaluate", "models")
    prompt = build_prompt(base, fine_tune, map_data, measured, count)
    if prompt_only:
        folder.mkdir(parents=True)
        (folder / "prompt.md").write_text(prompt, encoding="utf-8")
        return {"prompt": str(folder / "prompt.md"), "recipes": []}
    messages = [{"role": "user", "content": prompt}]
    errors: list[str] = []
    if reply is not None:
        text, by = Path(reply).read_text(encoding="utf-8"), None
        messages.append({"role": "assistant", "content": text})
        checked = check_reply(text, base, fine_tune)
    else:
        for attempt in range(retries + 1):
            text, by = ask(messages, provider, model)
            messages.append({"role": "assistant", "content": text})
            try:
                checked = check_reply(text, base, fine_tune)
                break
            except WwError as exc:
                errors.append(str(exc))
                if attempt == retries:
                    raise WwError(f"no valid recipe after {retries + 1} replies: {exc}") from exc
                messages.append(
                    {"role": "user", "content": f"That cannot be used: {exc}\nSend the corrected JSON block."}
                )
    b, _, f, _ = open_pair(base, fine_tune)
    folder.mkdir(parents=True)
    files = []
    for recipe, why in checked:
        data = {
            "name": recipe.name,
            "note": why,
            "editor": by,
            "rule": recipe.rule,
            "base": b.identity(),
            "fine_tune": f.identity(),
        }
        path = folder / f"{recipe.name}.json"
        path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        files.append(str(path))
    log = {"model": by, "errors": errors, "messages": messages}
    (folder / "exchange.json").write_text(
        json.dumps(log, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return {"model": by, "recipes": files, "rationales": {r.name: w for r, w in checked}, "text": text}
