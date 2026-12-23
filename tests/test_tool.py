"""The ``weightwright`` command and its API: CPU only, no network, no API key."""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

import torch
from safetensors.torch import load_file, save_file

import weightwright
from weightwright.errors import WwError
from weightwright.tool.building import apply, plan, verify
from weightwright.tool.cli import main
from weightwright.tool.comparison import compare
from weightwright.tool.demo import demo
from weightwright.tool.editor import build_prompt, check_reply, propose
from weightwright.tool.evaluation import compare_scores, evaluate
from weightwright.tool.inference import Generation, PairInMemory
from weightwright.tool.mapping import component_recipe, components, probe
from weightwright.tool.models import open_model
from weightwright.tool.recipes import from_rule, load_recipe, wise_ft
from weightwright.tool.searching import search
from weightwright.tool.tasks import grade, load_tasks

from .tool_models import ARCHITECTURES, make_pair

RULE = {"default": 0.0, "rules": [{"match": "mlp\\.", "layers": [1], "alpha": 1.0}]}
PUBLISHED = (
    Path(__file__).parent.parent / "release/huggingface/Llama-3.2-3B-Instruct-math-fable-repaired/recipe.json"
)
SHORT = Generation(max_new_tokens=6, batch_size=64)


def digests(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    return make_pair(tmp_path_factory.mktemp("pair"))


@pytest.fixture(scope="module")
def toy(tmp_path_factory):
    folder = tmp_path_factory.mktemp("demo") / "demo"
    demo(folder)
    return folder


@pytest.fixture
def copy(pair, tmp_path):
    """A pair the test may damage."""
    for p in pair:
        shutil.copytree(p, tmp_path / p.name)
    return tmp_path / pair[0].name, tmp_path / pair[1].name


# ---- apply and verify ---------------------------------------------------------------------------------------------
def test_apply_changes_exactly_the_tensors_of_the_rule(pair, tmp_path):
    base, ft = pair
    before = digests(base), digests(ft)
    record = apply(base, ft, RULE, tmp_path / "out")
    assert (digests(base), digests(ft)) == before
    b, f, o = (load_file(x / "model.safetensors") for x in (base, ft, tmp_path / "out"))
    picked = {k for k in b if ".layers.1.mlp." in k}
    assert set(o) == set(b) and len(picked) == 3
    assert all(torch.equal(o[k], f[k] if k in picked else b[k]) for k in b)
    assert {k.replace("text:", "model.") for k in record["tensors"]["changed"]} == picked
    saved = json.loads((tmp_path / "out/weightwright.json").read_text(encoding="utf-8"))
    assert saved["output_weight_sha256"] == {
        "model.safetensors": digests(tmp_path / "out")["model.safetensors"]
    }
    assert str(tmp_path) not in json.dumps(saved)
    result = verify(tmp_path / "out", base, ft)
    assert result["ok"] and result["changed"] == 3 and result["tensors_compared"] == len(b)


def test_apply_twice_gives_the_same_bytes_and_the_record_is_a_recipe(pair, tmp_path):
    apply(*pair, wise_ft(0.3), tmp_path / "a")
    again = apply(*pair, tmp_path / "a/weightwright.json", tmp_path / "b")
    assert again["same_as_recipe_output"] is True
    assert digests(tmp_path / "a")["model.safetensors"] == digests(tmp_path / "b")["model.safetensors"]


def test_edited_model_loads_and_generates(pair, tmp_path):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    apply(*pair, RULE, tmp_path / "out")
    tok, model = (c.from_pretrained(tmp_path / "out") for c in (AutoTokenizer, AutoModelForCausalLM))
    out = model.generate(**tok("copy a b c =>", return_tensors="pt"), max_new_tokens=3, do_sample=False)
    assert out.shape[1] > 5


def test_dry_run_writes_nothing(pair, tmp_path):
    p = plan(*pair, RULE)
    assert p["by_scale"] == {"0.0": p["tensors"] - 3, "1.0": 3}
    assert main(["apply", *map(str, pair), "--alpha", "0.5", "--dry-run", "--out", str(tmp_path / "x")]) == 0
    assert list(tmp_path.iterdir()) == []


def test_existing_output_is_never_overwritten(pair, tmp_path):
    (tmp_path / "out").mkdir()
    with pytest.raises(WwError, match="already exists"):
        apply(*pair, RULE, tmp_path / "out")


def test_several_shards(pair, tmp_path):
    apply(*pair, wise_ft(0.5), tmp_path / "out", max_shard_gb=2e-5)
    assert len(list((tmp_path / "out").glob("*.safetensors"))) > 2
    assert verify(tmp_path / "out", *pair)["ok"]


def test_verify_finds_changes(pair, tmp_path):
    apply(*pair, RULE, tmp_path / "out")
    path = tmp_path / "out/model.safetensors"
    tensors = load_file(path)
    tensors["model.norm.weight"][0] += 1
    save_file(tensors, path, metadata={"format": "pt"})
    result = verify(tmp_path / "out")
    assert not result["ok"] and "model.safetensors: changed" in result["problems"][0]
    # A forged record with the new hash is caught by recomputing the tensors.
    record = json.loads((tmp_path / "out/weightwright.json").read_text(encoding="utf-8"))
    record["output_weight_sha256"]["model.safetensors"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "out/weightwright.json").write_text(json.dumps(record), encoding="utf-8")
    assert verify(tmp_path / "out")["ok"]
    result = verify(tmp_path / "out", *pair)
    assert not result["ok"] and "text:norm.weight: not the value the rule gives" in result["problems"]


@pytest.mark.parametrize("model_type", ARCHITECTURES)
def test_architectures(model_type, tmp_path):
    """Written file, record and in-memory edit agree for every architecture listed in the README."""
    from transformers import AutoModelForCausalLM

    pair = make_pair(tmp_path, model_type)
    rule = from_rule({"default": 0.3, "rules": RULE["rules"]})
    apply(*pair, rule, tmp_path / "out")
    assert verify(tmp_path / "out", *pair)["ok"]
    memory = PairInMemory(*pair, device="cpu", dtype="float32")
    memory.use(rule.scales)
    x = torch.tensor([[1, 7, 8, 9]])
    with torch.inference_mode():
        want = AutoModelForCausalLM.from_pretrained(tmp_path / "out", dtype=torch.float32)(x).logits
        assert torch.equal(memory.model(x).logits, want)


@pytest.mark.parametrize("tied", [True, False])
def test_bfloat16_and_separate_embeddings(tied, tmp_path):
    pair = make_pair(tmp_path, dtype="bfloat16", tie_word_embeddings=tied)
    apply(*pair, wise_ft(0.5), tmp_path / "out")
    out = load_file(tmp_path / "out/model.safetensors")
    assert {t.dtype for t in out.values()} == {torch.bfloat16} and ("lm_head.weight" in out) is not tied


# ---- refusals -----------------------------------------------------------------------------------------------------
def test_refuses_what_cannot_be_edited(copy, tmp_path):
    base, ft = copy
    config = json.loads((ft / "config.json").read_text(encoding="utf-8"))

    def refused(pattern: str, *models) -> None:
        with pytest.raises(WwError, match=pattern):
            plan(*(models or (base, ft)), RULE)
        assert main(["compare", *map(str, models or (base, ft))]) == 1

    refused("no model folder", base, tmp_path / "nothing")
    (ft / "config.json").write_text(
        json.dumps({**config, "quantization_config": {"bits": 4}}), encoding="utf-8"
    )
    refused("quantized")
    (ft / "config.json").write_text(json.dumps({**config, "model_type": "qwen2"}), encoding="utf-8")
    refused("different architectures")
    (ft / "config.json").write_text(json.dumps(config), encoding="utf-8")
    (ft / "adapter_config.json").write_text("{}", encoding="utf-8")
    refused("adapter")
    (ft / "adapter_config.json").unlink()
    weights = ft / "model.safetensors"
    whole = weights.read_bytes()
    weights.write_bytes(whole[:-100])
    refused("damaged or incomplete")
    weights.write_bytes(b"\x10")
    refused("damaged or incomplete")
    weights.unlink()
    refused("no safetensors weights")
    index = {"weight_map": {"model.norm.weight": "model-00001-of-00002.safetensors"}}
    (ft / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
    refused("missing weight files")


def test_shape_mismatch_and_extra_tensors(copy, tmp_path):
    base, ft = copy
    path = ft / "model.safetensors"
    good = load_file(path)
    save_file({**good, "model.norm.weight": torch.ones(8)}, path)
    with pytest.raises(WwError, match="shape"):
        plan(base, ft, RULE)
    save_file({**good, "model.layers.0.extra.weight": torch.ones(8)}, path)
    with pytest.raises(WwError, match=r"allow-drop-ft-only|not in the base"):
        plan(base, ft, RULE)
    assert plan(base, ft, RULE, allow_drop_ft_only=True)["dropped_from_fine_tune"]


def test_padded_vocabulary_needs_a_flag(copy, tmp_path):
    base, ft = copy
    path = ft / "model.safetensors"
    t = load_file(path)
    t["model.embed_tokens.weight"] = torch.cat([t["model.embed_tokens.weight"], torch.zeros(8, 32)])
    save_file(t, path)
    with pytest.raises(WwError) as e:
        apply(base, ft, RULE, tmp_path / "out")
    assert "--allow-extra-vocab-rows" in str(e.value)
    assert not (tmp_path / "out").exists()
    apply(base, ft, RULE, tmp_path / "out", allow_extra_vocab_rows=True)
    assert verify(tmp_path / "out", base, ft)["ok"]


def test_not_enough_room(pair, tmp_path, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda _: types.SimpleNamespace(free=1000))
    with pytest.raises(WwError, match="disk space"):
        apply(*pair, RULE, tmp_path / "out")
    monkeypatch.undo()
    monkeypatch.setattr("weightwright.tool.building.ram_total_bytes", lambda: 1000)
    with pytest.raises(WwError, match="memory needed"):
        apply(*pair, RULE, tmp_path / "out")


def test_other_formats_and_training_logs_are_not_copied(copy, tmp_path):
    base, ft = copy
    for name in ("pytorch_model.bin", "model.gguf", "trainer_state.json"):
        (base / name).write_text("{}", encoding="utf-8")
    apply(base, ft, RULE, tmp_path / "out")
    names = {p.name for p in (tmp_path / "out").iterdir()}
    assert not names & {"pytorch_model.bin", "model.gguf", "trainer_state.json"}
    assert {"config.json", "tokenizer.json", "README.md", "weightwright.json"} <= names


# ---- recipes ------------------------------------------------------------------------------------------------------
def test_published_recipe_is_read_as_published():
    r = load_recipe(PUBLISHED)
    listed = json.loads(PUBLISHED.read_text(encoding="utf-8"))["tensors"]["lambda_1"]
    assert len(listed) == 36
    assert all(r.scales.plan(k, 2)[0] == 1.0 for k in listed)
    assert r.scales.plan("text:layers.11.mlp.up_proj.weight", 2)[0] == 0.0
    assert r.parents["base"]["revision"] and len(r.output_sha256) == 4


@pytest.mark.parametrize(
    "rule, message",
    [
        ({"default": 0, "rules": [{"match": "nothing", "alpha": 1}]}, "match no tensor"),
        ({"default": 0, "rules": [{"alpha": 1}]}, "match"),
        ({"default": 9}, "outside"),
        (
            {"default": 0, "rules": [{"match": "embed_tokens", "alpha": 1}, {"match": "head", "alpha": 0.5}]},
            "tied",
        ),
    ],
)
def test_bad_recipes(rule, message, tmp_path):
    pair = make_pair(tmp_path, tie_word_embeddings=True)
    for p in pair:  # some models store the tied head as a second tensor
        t = load_file(p / "model.safetensors")
        save_file({**t, "lm_head.weight": t["model.embed_tokens.weight"].clone()}, p / "model.safetensors")
    with pytest.raises(WwError, match=message):
        plan(*pair, rule)


# ---- tasks --------------------------------------------------------------------------------------------------------
def test_graders():
    cases = [("exact", " 42 ", "42", 1), ("contains", "it is 42.", "42", 1), ("regex", "x: 42", r"\d{2}$", 1),
             ("number", "so 1,234.0 apples", "1234", 1), ("number", "3 then 4", "3", 0),
             ("boxed", r"\boxed{\frac{1}{2}}", "0.5", 1), ("boxed", "0.5", "0.5", 0)]  # fmt: skip
    for grader, reply, answer, want in cases:
        task = load_tasks([{"set": "gain", "prompt": "q", "answer": answer, "grader": grader}])[0]
        assert grade(task, reply) is bool(want), (grader, reply)
        assert grade(task, "<think> 7 </think>" + reply) is bool(want)


def test_bad_task_files(tmp_path):
    good = {"set": "gain", "prompt": "q", "answer": "a"}
    changes = [
        ({"set": "other"}, "'set'"),
        ({"split": "x"}, "'split'"),
        ({"grader": "x"}, "grader"),
        ({"messages": []}, "exactly one"),
        ({"grader": "regex", "answer": "("}, "regex"),
    ]
    for change, message in changes:
        (tmp_path / "t.jsonl").write_text(
            json.dumps(good) + "\n" + json.dumps(good | change), encoding="utf-8"
        )
        with pytest.raises(WwError, match=message) as e:
            load_tasks(tmp_path / "t.jsonl")
        assert "line 2" in str(e.value)
    with pytest.raises(WwError, match="used twice"):
        load_tasks([{**good, "id": 1}, {**good, "id": 1}])


def test_repair_shares():
    tasks = load_tasks(
        [
            {"id": f"{s}{i}", "set": s, "prompt": "q", "answer": "a"}
            for s in ("gain", "keep")
            for i in range(50)
        ]
    )

    def model(gain: int, keep: int) -> dict:
        return {f"gain{i}": float(i < gain) for i in range(50)} | {
            f"keep{i}": float(i < keep) for i in range(50)
        }

    r = compare_scores(tasks, {"base": model(10, 40), "ft": model(40, 10), "edit": model(37, 34)})
    e = r["models"]["edit"]
    assert e["gain_kept"] == pytest.approx(0.9) and e["damage_recovered"] == pytest.approx(0.8)
    assert e["minus_base"]["gain"]["difference"] == pytest.approx(0.54)
    same = compare_scores(tasks, {"base": model(10, 40), "ft": model(11, 40), "edit": model(10, 40)})
    assert same["models"]["edit"]["gain_kept"] is None and not same["clear_gain"]


# ---- the whole flow on the demo pair ------------------------------------------------------------------------------
def test_demo(toy, tmp_path, monkeypatch):
    rows = load_tasks(toy / "tasks.jsonl")
    assert len(rows) == 520 and len({t.messages[0]["content"] for t in rows}) == 520
    demo(tmp_path / "again")
    for x in ("base/model.safetensors", "fine-tune/model.safetensors", "tasks.jsonl"):
        assert (tmp_path / "again" / x).read_bytes() == (toy / x).read_bytes()
    monkeypatch.setattr("weightwright.tool.demo.BASE_STEPS", 5)
    monkeypatch.setattr("weightwright.tool.demo.FT_STEPS", 5)
    demo(tmp_path / "new", train=True, seed=3)
    assert plan(tmp_path / "new/base", tmp_path / "new/fine-tune", RULE)["by_scale"]["1.0"] == 3


def test_flow(toy, tmp_path, capsys):
    b, f, t = (str(toy / x) for x in ("base", "fine-tune", "tasks.jsonl"))
    gen = ["--device", "cpu", "--max-new-tokens", "8", "--batch-size", "64"]
    assert main(["compare", b, f, "--out", str(tmp_path / "compare")]) == 0
    assert (
        main(["evaluate", b, f, "--tasks", t, "--split", "dev", "--out", str(tmp_path / "before"), *gen]) == 0
    )
    before = json.loads((tmp_path / "before/results.json").read_text(encoding="utf-8"))
    acc = {m: e["accuracy"] for m, e in before["models"].items()}
    assert before["clear_gain"] and before["clear_damage"], acc
    args = [b, f, "--tasks", t, "--answers", str(tmp_path / "before"), "--device", "cpu"]
    assert main(["probe", *args, "--out", str(tmp_path / "map.json")]) == 0
    rows = json.loads((tmp_path / "map.json").read_text(encoding="utf-8"))["rows"]
    assert len(rows) == 9 + 4
    assert main(["search", *args, *gen[2:], "--out", str(tmp_path / "search")]) == 0
    found = json.loads((tmp_path / "search/search.json").read_text(encoding="utf-8"))
    best = found["models"][found["best"]]
    assert found["best"] == "edit-1"
    assert best["gain_kept"] > 0.9 and best["damage_recovered"] > 0.8
    capsys.readouterr()
    out = tmp_path / "repaired"
    assert (
        main(["apply", b, f, "--recipe", str(tmp_path / "search/best.json"), "--out", str(out), "--json"])
        == 0
    )
    assert json.loads(capsys.readouterr().out)["tensors"]["changed"]
    assert main(["evaluate", b, f, str(out), "--tasks", t, "--split", "test", *gen]) == 0
    assert "repaired minus fine-tune" in capsys.readouterr().out
    assert main(["verify", str(out), b, f]) == 0


def test_search_uses_dev_tasks_only_and_repeats(toy, tmp_path):
    tasks = [json.loads(x) for x in (toy / "tasks.jsonl").read_text(encoding="utf-8").splitlines()]
    for x in tasks:
        if x["split"] == "test":
            x["prompt"], x["answer"] = "copy a", "never right"
    pair = toy / "base", toy / "fine-tune"
    opts = {"generation": SHORT, "device": "cpu", "groups": 2, "candidates": 1}
    a = search(*pair, toy / "tasks.jsonl", tmp_path / "a", **opts)
    b = search(*pair, tasks, tmp_path / "b", **opts)
    assert a["models"] == b["models"] and a["candidates"] == b["candidates"]
    with pytest.raises(WwError, match="no tasks with split 'dev'"):
        search(*pair, [x for x in tasks if x["split"] == "test"], tmp_path / "c", **opts)


def test_probe_scores_the_written_model(toy, tmp_path):
    pair = toy / "base", toy / "fine-tune"
    path = tmp_path / "mine.json"
    path.write_text(
        json.dumps({"default": 0.0, "rules": [{"match": "attn", "alpha": 1.0}]}), encoding="utf-8"
    )
    got = probe(*pair, toy / "tasks.jsonl", groups=1, recipes=[path], device="cpu")["rows"]
    rows = {r["name"]: r for r in got}
    assert rows["mine"]["gain"] == pytest.approx(rows["attention 0-3"]["gain"])


def test_components_cover_every_matrix_once(pair):
    _, reader = open_model(pair[0])
    parts = components(reader.num_layers, groups=2)
    recipes = [component_recipe([c]) for c in parts]
    for key in reader.tensors:
        hits = [r.name for r in recipes if r.scales.plan(key, 2)[0] == 1]
        assert len(hits) == (0 if "layernorm" in key else 1), (key, hits)  # norms in blocks are not probed


def test_sampling_repeats_with_the_seed(pair):
    tasks = [{"id": i, "set": "gain", "prompt": "copy a b", "answer": "a"} for i in range(3)]
    how = Generation(max_new_tokens=5, samples=3, temperature=1.0, seed=4)
    runs = [evaluate(list(pair), tasks, generation=how, device="cpu")["models"] for _ in range(2)]
    assert runs[0] == runs[1]
    with pytest.raises(WwError, match="temperature"):
        Generation(samples=2)


# ---- LLM editor ---------------------------------------------------------------------------------------------------
MAP = {"rows": [{"kind": "part", "name": "mlp 1", "gain": 0.8, "damage": 0.1}]}
GOOD = f"""The gain is in block 1.
```json
{json.dumps({"recipes": [{"name": "mlp-1", "rationale": "map", "rule": RULE}]})}
```"""


@pytest.fixture
def endpoint(monkeypatch):
    """A local OpenAI-compatible server that sends the replies in ``server.replies``."""

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            self.server.seen.append((self.path, self.headers.get("Authorization"), body))
            reply = self.server.replies.pop(0)
            code = 200 if isinstance(reply, str) else reply
            data = (
                {"model": "served-model", "choices": [{"message": {"content": reply}}]} if code == 200 else {}
            )
            self.send_response(code)
            self.end_headers()
            self.wfile.write(json.dumps(data).encode())

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    server.seen, server.replies = [], []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setenv("WEIGHTWRIGHT_LLM_BASE_URL", f"http://127.0.0.1:{server.server_port}/v1")
    monkeypatch.setenv("WEIGHTWRIGHT_LLM_MODEL", "asked-model")
    monkeypatch.setenv("WEIGHTWRIGHT_LLM_API_KEY", "test-key")
    yield server
    server.shutdown()
    server.server_close()


def test_propose_through_an_openai_compatible_endpoint(pair, tmp_path, endpoint):
    endpoint.replies = ["no json here", GOOD]
    r = propose(*pair, MAP, tmp_path / "out")
    path, auth, body = endpoint.seen[-1]
    assert path == "/v1/chat/completions" and auth == "Bearer test-key" and body["model"] == "asked-model"
    assert len(endpoint.seen) == 2 and "cannot be used" in body["messages"][-1]["content"]
    assert r["model"] == "served-model"
    assert "test-key" not in (tmp_path / "out/exchange.json").read_text(encoding="utf-8")
    assert plan(*pair, tmp_path / "out/mlp-1.json")["by_scale"]["1.0"] == 3
    endpoint.replies = [500]
    with pytest.raises(WwError, match="answered 500"):
        propose(*pair, MAP, tmp_path / "other")
    assert not (tmp_path / "other").exists()


def test_propose_without_an_api(pair, tmp_path, monkeypatch):
    for name in ("WEIGHTWRIGHT_LLM_BASE_URL", "ANTHROPIC_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(WwError, match="no LLM is configured"):
        propose(*pair, MAP, tmp_path / "x")
    r = propose(*pair, MAP, tmp_path / "prompt", prompt_only=True)
    prompt = Path(r["prompt"]).read_text(encoding="utf-8")
    assert "3 decoder blocks" in prompt and "| part | mlp 1 | 80 % | 10 % |" in prompt
    assert prompt == build_prompt(*pair, MAP, None, 2)
    (tmp_path / "reply.txt").write_text(GOOD, encoding="utf-8")
    r = propose(*pair, MAP, tmp_path / "out", reply=tmp_path / "reply.txt")
    assert [Path(p).name for p in r["recipes"]] == ["mlp-1.json"]


def test_propose_through_the_anthropic_package(pair, tmp_path, monkeypatch):
    seen = {}

    class Stream:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def get_final_message(self):
            block = types.SimpleNamespace(type="text", text=GOOD)
            return types.SimpleNamespace(stop_reason=seen["stop"], content=[block], model="claude-test")

    class Client:
        def __init__(self):
            self.messages = types.SimpleNamespace(stream=lambda **kw: seen.update(kw) or Stream())

    fake = types.ModuleType("anthropic")
    fake.Anthropic = Client
    fake.AnthropicError = type("AnthropicError", (Exception,), {})
    fake.APIStatusError = type("APIStatusError", (fake.AnthropicError,), {})
    fake.AuthenticationError = type("AuthenticationError", (fake.APIStatusError,), {})
    monkeypatch.setitem(sys.modules, "anthropic", fake)
    seen["stop"] = "end_turn"
    assert propose(*pair, MAP, tmp_path / "out", provider="claude")["model"] == "claude-test"
    assert seen["thinking"] == {"type": "adaptive"} and "temperature" not in seen
    seen["stop"] = "refusal"
    with pytest.raises(WwError, match="refusal"):
        propose(*pair, MAP, tmp_path / "x", provider="claude")


@pytest.mark.parametrize(
    "reply, message",
    [
        ("nothing", "no JSON block"),
        ('{"recipes": [{"name": "a"}]}', "no 'rule'"),
        ('{"recipes": [{"name": "../a", "rule": {"default": 0}}]}', "name must be"),
        ('{"recipes": [{"name": "a", "rule": {"default": 0, "rules": [{"match": "z", "alpha": 1}]}}]}', "no tensor"),
        ('{"recipes": [{"name": "a", "rule": {"rules": [{"match": "head", "rows": {"ids_file": "x"}}]}}]}', "ids_file"),
    ],
)  # fmt: skip
def test_unusable_replies(reply, message, pair):
    with pytest.raises(WwError, match=message):
        check_reply(reply, *pair)


# ---- command line -------------------------------------------------------------------------------------------------
def test_errors_are_short_and_say_what_to_do(tmp_path, capsys):
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b")]) == 1
    err = capsys.readouterr().err
    assert err.startswith("error: no model folder") and "\nfix: " in err and "Traceback" not in err
    assert main(["compare", str(tmp_path / "a"), str(tmp_path / "b"), "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False


def test_compare_shows_problems(copy, capsys):
    base, ft = copy
    t = load_file(ft / "model.safetensors")
    save_file({**t, "model.norm.weight": torch.ones(8)}, ft / "model.safetensors")
    assert compare(base, ft)["problems"]
    assert main(["compare", str(base), str(ft)]) == 1
    assert "problem: " in capsys.readouterr().out


def test_api_names_are_importable():
    for name in weightwright.__all__:
        assert getattr(weightwright, name) is not None
    with pytest.raises(AttributeError):
        weightwright.nothing  # noqa: B018
