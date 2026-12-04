"""A campaign is an open run folder that lives across many commands (run folder: ``docs/PLAN.md §3``).

Files in the run (all writes go through ``RunDir``, so each one is in the hash-chained event log):

    campaign.json           arm, label, seed, settings (from the pre-registration), base model, splits
    state.json              rounds, candidates, version, budget used, status (rewritten after every step)
    rounds/rN/items.json    the round's discovery and validation item ids
    rounds/rN/*.json        discovery summary, validation results
    candidates/<id>/        program.py, intent.safetensors, realized.safetensors, candidate.json
    diagnosis/, analysis/   diagnosis tables, the editor's analysis scripts and their results
    artifacts/              directions and statistics that edit programs may read
    patches/                the patch stack (committed edits)
    outputs/, prompts/, logs/   every generation job, raw answer and graded answer

The campaign ends by the stopping rule, the budget or the editor (``ended``). ``close`` adds the editor
transcript and finalizes the run; after that it is read-only and ``ww verify`` checks it.
"""

from __future__ import annotations

import contextlib
import json
import os
import time
from pathlib import Path
from typing import Any

from weightwright.campaign.config import CampaignConfig
from weightwright.campaign.data import CampaignData
from weightwright.edits.stack import PatchStack
from weightwright.errors import WwError
from weightwright.provenance.events import utc_now
from weightwright.provenance.hashing import sha256_json
from weightwright.provenance.run import RunDir

CAMPAIGN = "campaign.json"
STATE = "state.json"
ARMS = ("editor", "blind", "closedform")
ENV_CAMPAIGN = "WW_CAMPAIGN"


def initial_state() -> dict[str, Any]:
    return {
        "status": "open",
        "version": 0,
        "rounds": [],
        "no_gain_streak": 0,
        "stop_reason": None,
        "prefill_tokens": {"diagnosis": 0, "screening": 0},
    }


class Campaign:
    def __init__(self, run: RunDir, settings: Any):
        self.run = run
        self.settings = settings
        self._data: CampaignData | None = None

    # ---- creation and opening -----------------------------------------------------------------------------------
    @classmethod
    def create(
        cls,
        settings: Any,
        arm: str,
        label: str,
        seed: str | None = None,
        *,
        prereg_name: str,
        dev_overrides: dict[str, Any] | None = None,
    ) -> Campaign:
        """Start a campaign under a locked pre-registration. ``dev_overrides`` makes a ``phase="dev"`` smoke
        campaign (smaller settings, uncommitted prereg allowed); it is never evidence."""
        from weightwright.domains.pack import GSM8K_NO_THINKING, MATH_GUARD_NO_THINKING
        from weightwright.eval.evaluate import DEFAULT_EVAL_ENGINE
        from weightwright.experiments.common import BF16, NO_AUTH, NO_TEACHER, model_section
        from weightwright.protocol.prereg import lock_prereg

        if arm not in ARMS:
            raise WwError(f"arm must be one of {ARMS}")
        if arm != "editor" and not seed:
            raise WwError(f"the {arm} arm needs a seed", fix="pass --seed (recorded in the pre-registration)")
        dev = dev_overrides is not None
        prereg = lock_prereg(prereg_name, require_committed=not dev)
        content = prereg["content"]
        if not dev and content.get("status") != "approved":
            raise WwError(
                f"prereg/{prereg_name}.yaml has status {content.get('status')!r}, not 'approved'",
                fix="the operator approves the pre-registration; set `status: approved` and commit it first",
            )
        cfg = CampaignConfig.from_dict({**content["campaign"], **(dev_overrides or {})})
        if cfg.force_commit and not dev:
            raise WwError("force_commit is for development smoke campaigns only")
        data = CampaignData.load(settings, expected=content.get("split_hashes"))
        model = model_section(settings, content["model"])  # the student named in the pre-registration
        per_round = cfg.answers_per_round()
        settings.ensure()
        run = RunDir.create(
            settings.runs_dir,
            kind=f"{prereg_name.lower()}-{arm}" if not dev else f"{prereg_name.lower()}-{arm}-smoke",
            phase="dev" if dev else "A",
            deep_env=not dev,
            model=model,
            datasets=[
                {"name": n, "splits": s.hashes(), "sizes": s.sizes(), "seed": s.seed, "source": s.source}
                for n, s in data.splits.items()
            ],
            seeds=[
                {
                    "rule": 'seed_of(item_id, seed_index) = int(sha256(f"{item_id}:{seed_index}")[:8], 16)',
                    "seed_indices": list(cfg.seed_indices),
                    "guard_seed_indices": list(cfg.guard_seed_indices),
                    "arm_seed": seed,
                }
            ],
            sampling={
                "gsm8k": GSM8K_NO_THINKING.describe(),
                "guard": MATH_GUARD_NO_THINKING.describe(),
                "engine": DEFAULT_EVAL_ENGINE,
            },
            budgets={"per_round_answers": per_round, **cfg.to_dict()},
            teachers=NO_TEACHER,
            authorizations=NO_AUTH,
            quantization=BF16,
        )
        run.write_json("prereg.json", {k: prereg[k] for k in ("name", "path", "sha256", "commit")})
        run.write_text("prereg.yaml", prereg["text"])
        run.log("prereg_locked", **{k: prereg[k] for k in ("name", "path", "sha256", "commit")})
        base_id = sha256_json(model["files"])
        stack = PatchStack.create(
            run.path / "patches", base_id, {"model": model["id"], "revision": model["revision"]}
        )
        run.record_file("patches/stack.json")
        run.write_json(
            CAMPAIGN,
            {
                "arm": arm,
                "label": label,
                "seed": seed,
                "phase": "dev" if dev else "A",
                "prereg": {k: prereg[k] for k in ("name", "path", "sha256", "commit")},
                "config": cfg.to_dict(),
                "base_dir": model["path"],
                "base_id": base_id,
                "created": utc_now(),
            },
        )
        run.write_json(STATE, initial_state())
        run.log("campaign_started", arm=arm, label=label, seed=seed)
        c = cls(run, settings)
        c._data = data
        assert len(stack) == 0
        return c

    @classmethod
    def open(cls, settings: Any, ref: str | None) -> Campaign:
        ref = ref or os.environ.get(ENV_CAMPAIGN)
        if not ref:
            raise WwError("no campaign given", fix=f"pass --campaign RUN_ID or set {ENV_CAMPAIGN}")
        p = Path(ref)
        path = p if p.is_dir() else settings.runs_dir / ref
        if not (path / CAMPAIGN).is_file():
            raise WwError(
                f"campaign {ref!r} not found", fix=f"pass a campaign run id under {settings.runs_dir}"
            )
        return cls(RunDir(path), settings)

    # ---- reading ------------------------------------------------------------------------------------------------
    @property
    def info(self) -> dict[str, Any]:
        return self.run.read_json(CAMPAIGN)

    @property
    def config(self) -> CampaignConfig:
        return CampaignConfig.from_dict(self.info["config"])

    @property
    def arm(self) -> str:
        return self.info["arm"]

    @property
    def base_dir(self) -> Path:
        return Path(self.info["base_dir"])

    @property
    def stack(self) -> PatchStack:
        return PatchStack(self.run.path / "patches")

    @property
    def data(self) -> CampaignData:
        if self._data is None:
            import yaml

            content = yaml.safe_load((self.run.path / "prereg.yaml").read_text(encoding="utf-8"))
            self._data = CampaignData.load(self.settings, expected=content.get("split_hashes"))
        return self._data

    def state(self) -> dict[str, Any]:
        return self.run.read_json(STATE)

    def save_state(self, st: dict[str, Any]) -> None:
        self.run.write_json(STATE, st)

    def current_round(self, st: dict[str, Any] | None = None, require_open: bool = True) -> dict[str, Any]:
        st = st or self.state()
        if not st["rounds"]:
            raise WwError("no round has started", fix="run `ww campaign round`")
        rnd = st["rounds"][-1]
        if require_open and rnd["status"] != "open":
            raise WwError(
                f"round {rnd['index']} is {rnd['status']}",
                fix="start the next round with `ww campaign round`, or end the campaign",
            )
        return rnd

    def require_open(self, st: dict[str, Any] | None = None) -> dict[str, Any]:
        st = st or self.state()
        if self.run.finalized:
            raise WwError("the campaign is closed (its run is finalized)")
        if st["status"] != "open":
            raise WwError(
                f"the campaign has ended ({st['stop_reason']})",
                fix="nothing more to do in this campaign; the final test is run by the experiment",
            )
        return st

    # ---- budget ---------------------------------------------------------------------------------------------------
    def answers_used(self) -> dict[str, Any]:
        """Generated answers and tokens by purpose, counted from the graded output files."""
        out: dict[str, Any] = {"discovery": 0, "validation": 0, "guard": 0, "generated_tokens": 0}
        for f in sorted((self.run.path / "outputs").glob("*_graded.jsonl")):
            name = f.name[: -len("_graded.jsonl")]
            purpose = "discovery" if "_discovery" in name else "validation" if "_val_" in name else "guard"
            with open(f, encoding="utf-8") as fh:
                rows = [json.loads(line) for line in fh if line.strip()]
            out[purpose] += len(rows)
            out["generated_tokens"] += sum(r["n_tokens"] for r in rows)
        return out

    def charge_prefill(self, kind: str, tokens: int, what: str) -> None:
        st = self.state()
        st["prefill_tokens"][kind] = st["prefill_tokens"].get(kind, 0) + int(tokens)
        if kind == "diagnosis" and st["rounds"]:
            st["rounds"][-1]["prefill_used"] = st["rounds"][-1].get("prefill_used", 0) + int(tokens)
        self.save_state(st)
        self.run.log("prefill_charged", kind=kind, tokens=int(tokens), what=what)

    def prefill_left(self) -> int:
        rnd = self.current_round()
        return self.config.prefill_budget - rnd.get("prefill_used", 0)


# ---- one GPU user at a time -----------------------------------------------------------------------------------
def _alive(pid: Any) -> bool:
    """Whether the lock holder still runs. Only checked on POSIX (GPU work runs in WSL): on Windows,
    ``os.kill(pid, 0)`` would terminate the process, so a lock there is always treated as held."""
    if not isinstance(pid, int):
        return False
    if os.name != "posix":
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:
        return True  # exists, but owned by another user
    return True


@contextlib.contextmanager
def gpu_lock(settings: Any, who: str):
    """A lock file in the cache directory, so two campaigns never share the GPU by accident."""
    settings.ensure()
    path = Path(settings.cache_dir) / "gpu.lock"
    for _ in range(2):
        try:
            fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                holder = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                holder = {}
            pid = holder.get("pid")
            if _alive(pid):
                raise WwError(
                    f"the GPU is busy: {holder.get('who')} (pid {pid}) since {holder.get('since')}",
                    fix="wait for that command to finish, then run this one again",
                ) from None
            path.unlink(missing_ok=True)  # stale lock from a crashed process
            continue
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"who": who, "pid": os.getpid(), "since": utc_now(), "t": time.time()}, f)
        break
    else:
        raise WwError(f"could not take the GPU lock {path}")
    try:
        yield
    finally:
        path.unlink(missing_ok=True)
