# results/

Your measurements go here. `eval/suite.sh` writes `run_<timestamp>/`
directories with `smoke.log`, `bench.log`, `concurrency.log` and (with
`NEEDLE=1`) `needle.log`.

Suggested fields to record alongside (fill from `scripts/status.sh` and the
eval scripts) — especially the concurrency numbers, which no one has
published yet for this model on gfx1151:

| Field | Example |
| --- | --- |
| Date / image digest / vLLM version | 2026-12-19, sha256:790e75b1…, 0.36.0rc1.dev409 |
| CTX / GMU / MAXSEQS / MTP / COMPILATION | 131072 / 0.85 / 16 / mtp 3 / mode 3 |
| TTFT (short prompt, c=1) | 0.8 s |
| Single-stream decode (effort low, temp 0) | 26.4 tok/s |
| c=4: per-user / aggregate | 21.0 / 84.3 tok/s |
| c=8: per-user / aggregate | 17.2 / 137.5 tok/s |
| c=16: per-user / aggregate | 12.9 / 206.2 tok/s |
| MTP acceptance | (from the server log: "Spec decode metrics" / acceptance length) |
| Needle retrieval | 131072 @ depth 0.5 PASS, 410 s |
| GTT total / used at rest | 124 GiB / 63 GiB |
| OS / kernel / driver | Ubuntu 26.04, 6.18.x, amdgpu |

Everything cited in the top-level README.md comes from public sources (the
vLLM PR #75856 MI300X measurements); nothing here is silently substituted.
