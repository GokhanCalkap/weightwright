"""A torch session on one campaign version: the loaded model, a prefill token meter, teacher-forced texts and
candidate screening (steps R4, R6).

Screening (R6) measures, on fixed drift texts, the mean per-token KL divergence of the candidate from the
current version (``kl_step``) and from the base model (``kl_total``). A candidate over either pre-registered
limit is rejected before any generation is spent on it. As an information-only proxy it also reports the change
in the mean NLL of the round's discovery reference solutions.
"""

from __future__ import annotations

from typing import Any

import torch

from weightwright.campaign.data import reference_text
from weightwright.campaign.versions import LiveVersion
from weightwright.edits.patch import ModelWeights, RealizedDiff
from weightwright.errors import WwError
from weightwright.lab.scoring import TFText


class BudgetExceeded(WwError):
    pass


class TokenMeter:
    """Counts the tokens of every forward pass of the model (prefill budget). Raises once ``limit`` is passed."""

    def __init__(self, model: Any, limit: int | None = None):
        self.tokens = 0
        self.limit = limit
        inner = model.model

        def pre(_m, args, kwargs):
            x = kwargs.get("input_ids")
            if x is None and args:
                x = args[0]
            if x is None:
                x = kwargs.get("inputs_embeds")
            n = int(x.shape[0] * x.shape[1]) if x is not None and x.dim() >= 2 else 0
            if self.limit is not None and self.tokens + n > self.limit:
                raise BudgetExceeded(
                    f"prefill budget of this round is used up ({self.tokens:,} of {self.limit:,} tokens)",
                    fix="design candidates from what you have, or validate and start the next round",
                )
            self.tokens += n

        self._h = inner.register_forward_pre_hook(pre, with_kwargs=True)

    def close(self) -> None:
        self._h.remove()


class Session:
    def __init__(self, campaign: Any, version: int | None = None, limit: int | None = None):
        from weightwright.runtime.torch_model import load_text_model

        self.c = campaign
        self.lm = load_text_model(campaign.base_dir)
        self.model = self.lm.model
        self.tok = self.lm.tokenizer
        self.weights = ModelWeights(self.model)
        self.live = LiveVersion(self.weights, campaign.stack, 0)
        target = campaign.state()["version"] if version is None else version
        self.live.go(target)
        self.meter = TokenMeter(self.model, limit)
        from weightwright.sysinfo import memory_snapshot

        campaign.run.log("resources", at="torch session loaded", **memory_snapshot())

    def close(self) -> None:
        self.meter.close()

    # ---- texts ------------------------------------------------------------------------------------------------
    def tf(self, pack: Any, question: str, completion: str, id_: str = "") -> TFText:
        p = self.tok(pack.chat_prompt(self.tok, question), add_special_tokens=False)["input_ids"]
        c = self.tok(completion, add_special_tokens=False)["input_ids"]
        if not c:
            raise WwError(f"empty completion for {id_}")
        return TFText(id_, p + c, len(p))

    def reference_texts(self, items: list[dict[str, Any]], pack: Any) -> list[TFText]:
        return [self.tf(pack, it["question"], reference_text(it), it["id"]) for it in items]

    def drift_texts(self) -> list[TFText]:
        from weightwright.domains.pack import GSM8K_NO_THINKING, MATH_GUARD_NO_THINKING

        out = []
        for it in self.c.data.drift(self.c.config):
            pack = MATH_GUARD_NO_THINKING if it["id"].startswith("math/") else GSM8K_NO_THINKING
            out.append(self.tf(pack, it["question"], reference_text(it), it["id"]))
        return out

    # ---- measurements -----------------------------------------------------------------------------------------
    @torch.no_grad()
    def _logp(self, t: TFText) -> torch.Tensor:
        ids = torch.tensor([t.token_ids], device=next(self.model.parameters()).device)
        logits = self.model(input_ids=ids, use_cache=False).logits[0, t.start - 1 : -1].float()
        return torch.log_softmax(logits, -1)

    @torch.no_grad()
    def nll(self, texts: list[TFText]) -> list[float]:
        out = []
        for t in texts:
            lp = self._logp(t)
            tgt = torch.tensor(t.token_ids[t.start :], device=lp.device)
            out.append(float(-lp.gather(-1, tgt[:, None]).mean()))
        return out

    @torch.no_grad()
    def kl_to_current(self, diffs: list[RealizedDiff], texts: list[TFText]) -> float:
        """Mean KL (nats/token) of the candidate from the current version over ``texts``; the model is left at the
        current version, bit-exact."""
        kls = []
        for t in texts:
            self.live.put_candidate(diffs)
            lb = self._logp(t)
            self.live.drop_candidate()
            la = self._logp(t)
            kls.append(float((lb.exp() * (lb - la)).sum(-1).mean()))
        return sum(kls) / len(kls)

    @torch.no_grad()
    def screen(
        self, diffs: list[RealizedDiff], drift: list[TFText], proxy: list[TFText] | None = None
    ) -> dict[str, Any]:
        """KL of the candidate from the current version and from the base model, and the NLL proxy."""
        cur = self.live.at
        kl_step, kl_total = [], []
        for t in drift:
            self.live.put_candidate(diffs)
            lb = self._logp(t)
            self.live.drop_candidate()
            la = self._logp(t)
            kl_step.append(float((lb.exp() * (lb - la)).sum(-1).mean()))
            if cur == 0:
                kl_total.append(kl_step[-1])
            else:
                self.live.go(0)
                l0 = self._logp(t)
                self.live.go(cur)
                kl_total.append(float((lb.exp() * (lb - l0)).sum(-1).mean()))
        out: dict[str, Any] = {
            "drift_texts": len(drift),
            "kl_step": _mean_se(kl_step),
            "kl_total": _mean_se(kl_total),
        }
        if proxy:
            before = self.nll(proxy)
            self.live.put_candidate(diffs)
            after = self.nll(proxy)
            self.live.drop_candidate()
            d = [b - a for a, b in zip(before, after, strict=True)]
            out["proxy_nll_change"] = {
                **_mean_se(d),
                "texts": len(d),
                "how_to_read": "mean change in NLL (nats/token) of the discovery reference solutions; "
                "negative = the candidate finds the reference solutions more likely. Information only.",
            }
        return out


def _mean_se(xs: list[float]) -> dict[str, float]:
    n = len(xs)
    m = sum(xs) / n if n else float("nan")
    if n < 2:
        return {"mean": m, "se": float("nan"), "max": max(xs) if xs else float("nan")}
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return {"mean": m, "se": (var / n) ** 0.5, "max": max(xs)}
