"""M6.1 feasibility helpers (pure parsing and statistics; the run itself needs the GPU)."""

from weightwright.experiments.m6 import length_stats, parse_engine_log

LOG = "\n".join(
    [
        "(EngineCore pid=1) INFO 11-07 04:40:23 [model_runner.py:428] Model loading took 7.81 GiB memory and 3.8 s",
        "(EngineCore pid=1) INFO 11-07 04:40:51 [gpu_worker.py:772] Available KV cache memory: 1.25 GiB",
        "(EngineCore pid=1) INFO 11-07 04:40:51 [kv_cache_utils.py:1147] GPU KV cache size: 41,216 tokens, "
        "Maximum concurrency for 34,816 tokens per request: 1.18x",
    ]
)


def test_parse_engine_log():
    p = parse_engine_log(LOG)
    assert p == {
        "kv_cache_tokens": 41216,
        "max_concurrency": 1.18,
        "concurrency_at_tokens": 34816,
        "model_load_gib": 7.81,
        "kv_cache_gib": 1.25,
    }
    assert parse_engine_log("nothing")["kv_cache_tokens"] is None


def test_length_stats():
    rows = [{"n_tokens": n, "finish": "stop"} for n in (100, 200, 300)] + [
        {"n_tokens": 1000, "finish": "length"}
    ]
    s = length_stats(rows, 1000)
    assert s["n"] == 4 and s["median"] == 250 and s["max"] == 1000 and s["cut_share"] == 0.25
    assert s["tokens_total"] == 1600
    assert length_stats([], 10) == {"n": 0}


def test_kv_shortfall_and_gpu_share():
    from weightwright.experiments.m6 import gpu_util_from_free, parse_kv_shortfall

    msg = (
        "ValueError: To serve at least one request with the model's max seq len (34816), (1.23 GiB KV cache is "
        "needed, which is larger than the available KV cache memory (0.29 GiB). Based on the available memory, "
        "the estimated maximum model length is 4032. Try increasing"
    )
    assert parse_kv_shortfall(msg) == {
        "kv_needed_gib": 1.23,
        "kv_available_gib": 0.29,
        "estimated_max_model_len": 4032,
    }
    assert parse_engine_log(msg)["estimated_max_model_len"] == 4032
    assert parse_kv_shortfall("fine") == {}
    assert gpu_util_from_free(1251, 12227) == 0.857
    assert gpu_util_from_free(0, 12227) == 0.92


def test_gpu_memory_uses_cuda_view_and_falls_back(monkeypatch):
    """Seen in one run: nvidia-smi under WSL showed 170 MiB used while CUDA had 10.69/11.91 GiB free."""
    from weightwright import sysinfo
    from weightwright.experiments import m6

    calls = []

    def fake(args, timeout=None, cwd=None):
        calls.append(args[0])
        if args[0] == "nvidia-smi":
            return 0, "170, 12227\n"
        return 0, "some torch warning\nWWMEM 10946 12195\n"

    monkeypatch.setattr(sysinfo, "run_cmd", fake)
    assert m6._gpu_memory() == (12195 - 10946, 12195)
    assert m6.gpu_util_from_free(*m6._gpu_memory()) < 0.88
    monkeypatch.setattr(sysinfo, "run_cmd", lambda args, timeout=None, cwd=None: (
        (1, "no CUDA") if args[0] != "nvidia-smi" else (0, "170, 12227\n")))  # fmt: skip
    assert m6._gpu_memory() == (170, 12227)
