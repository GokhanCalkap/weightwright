# M2 parity: vLLM vs torch teacher-forced log-probabilities

Run `20261105T220818Z-m2-parity-074dcc`. Every number below is read from `results.json`.

- items: 16, scored tokens: 4180
- mean |Δ logprob|: 0.0167 nats (threshold <= 0.05)
- p99 |Δ logprob|: 0.1406; max 0.3809
- mean signed Δ (vLLM − torch): -0.0008 (threshold |x| <= 0.02)
- top-1 agreement: 0.9888 (threshold >= 0.97)
- approximate KL on vLLM top-20 (secondary): 0.00052
- torch kernels: {"torch_chunk_gated_delta_rule": "fla.ops.gated_delta_rule.chunk.chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule": "fla.ops.gated_delta_rule.fused_recurrent.fused_recurrent_gated_delta_rule", "causal_conv1d_fn": "torch fallback (transformers)", "causal_conv1d_update": "torch fallback (transformers)", "hub_kernels_package": "not installed"}

**Verdict: PASS** against the pre-registered thresholds.

Reproduce: see `prereg.yaml` and the job files in `prompts/`; check with `ww verify 20261105T220818Z-m2-parity-074dcc`.
