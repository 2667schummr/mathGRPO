# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

mathGRPO is a single-GPU LoRA LLM-RL trainer for improving mathematical reasoning in open-source models. It implements REINFORCE and GRPO (Group Relative Policy Optimization) on top of a HuggingFace causal LM with a PEFT LoRA adapter, entirely from scratch (no TRL/RLHF library) — the base model stays frozen and only LoRA adapter weights are trained.

This originated as a course assignment (internal package/dir names still say `hw4` in a couple of stale spots — see Known Issues below) and retains `# TODO(student): ...` comment blocks documenting the intended algorithm before the implementation that follows them. All such blocks in the current tree are already implemented; treat the comment text as the spec/derivation for the code beneath it, not as an outstanding task, unless you find one with no implementation following it.

## Commands

Install dependencies (uv-managed project):
```bash
uv sync
```

Run training (main entrypoint is `src/mathGRPO/train.py`, run directly — not currently wired through `mathGRPO.cli`):
```bash
python src/mathGRPO/train.py --task format_copy --algo grpo --steps 51 --batch_size 8 --group_size 6 \
  --max_new_tokens 24 --ppo_epochs 2 --minibatch_size 8 --grad_accum_steps 6 --clip_eps 0.2 \
  --wandb_project test --wandb_name format_copy_grpo --sample_log_n 6 --eval_interval 50 \
  --save_interval 50 --warmup_steps 10
```
This exact command (from `test_commands.txt`) is the standard smoke test: `format_copy` is a tiny synthetic task (copy an integer into `<answer>...</answer>` XML) used for fast end-to-end correctness checks of the RL pipeline before running the real `math_hard` task (level-5 Hendrycks MATH problems, boxed-answer format). Use `--no-wandb_enabled` to disable W&B and log to `runs/<output_dir>/metrics.jsonl` only.

There is no automated test suite (no pytest config); correctness is verified by running the training loop above and inspecting logged metrics (reward, KL, clip fraction, loss) for sane behavior over a handful of steps.

Remote/cloud training via Modal (`scripts/modal_train.py`) — currently broken, see Known Issues:
```bash
modal run scripts/modal_train.py -- --task format_copy --algo grpo ...
```

## Architecture

**Training loop (`train.py`)** is the orchestrator. Each step:
1. `task.sample_train_batch(batch_size)` → prompts + metadata (`TaskExample`s)
2. `HFSampler.rollout(...)` generates `group_size` completions per prompt (all prompts batched together, `batch_size * group_size` total sequences), and computes both **old** (current policy, no-grad) and **reference** per-token log-probs. Reference log-probs come from the *same* PEFT model with `policy_model.disable_adapter()` — there is no separate frozen reference model.
3. `task.reward(...)` scores each completion text → per-completion scalar reward + an `info` dict of diagnostic sub-metrics (these get auto-aggregated into W&B under the task's namespace).
4. `compute_group_advantages` normalizes rewards *within* each group of `group_size` completions sharing a prompt (group-relative advantage, the "GRPO" part), optionally followed by a full-batch z-score (`maybe_normalize_advantages`).
5. Rewards/advantages/log-probs/masks are packed into a `RolloutBatch` and handed to the selected `RLAlgorithm.update(...)` (`GRPO` or `Reinforce`), which does the actual policy-gradient backward pass and optimizer step(s), split into minibatches via `iter_minibatches`.
6. Periodic eval (`task.evaluate(...)`, greedy decoding) and LoRA-adapter checkpointing (`save_checkpoint`, saves adapter + optimizer state + manifest under `<output_dir>/checkpoints/step_XXXXXX/`).

**Module layout** (`src/mathGRPO/`):
- `config.py` — single `TrainConfig` dataclass holding every hyperparameter; `train.py`'s argparse is a 1:1 mirror of its fields (defaults pulled from `TrainConfig`, not hardcoded).
- `models/load.py` — loads the base model + wraps it in a PEFT LoRA adapter (`load_lora_policy_model_and_tokenizer`); only params with `"lora_"` in their name get `requires_grad=True` and are kept in fp32 for optimizer stability even when the base model is bf16. Also has `tokenize_chat_prompts` (left-padded chat-template tokenization shared by rollout, training, and eval) and a separate `load_inference_model_and_tokenizer` path for loading a saved adapter for eval-only use.
- `models/logprobs.py` — core numerical primitives: `compute_per_token_logprobs` (next-token log-probs via `F.cross_entropy` fused log_softmax+gather, avoiding materializing a dense `[B,L,V]` log-softmax tensor), `build_completion_mask` (masks out prompt/padding, keeps only generated-completion positions), `approx_kl_from_logprobs` (unbiased sampled-KL estimator: `exp(delta) - delta - 1`), and masked-mean helpers.
- `rollout/` — `sampler_base.py` defines the `RolloutOutput` contract; `hf_sampler.py` (`HFSampler`) is the only sampler implementation, using `model.generate` with `num_return_sequences=group_size`; `rollout_buffer.py` defines `RolloutBatch` (the trainer-facing shape) and `iter_minibatches` (shuffled minibatching shared by both algorithms).
- `rl/` — `base.py` defines `AlgoConfig` + the `RLAlgorithm` interface; `grpo.py` and `reinforce.py` are the two concrete algorithms. Both share the same minibatch loop, gradient-accumulation, non-finite-loss/grad skip-and-continue logic, and grad-clipping, but differ in the policy-gradient objective: GRPO uses a PPO-style clipped importance-ratio surrogate against `old_logprobs` (needs `ppo_epochs` potentially > 1), REINFORCE is strictly single-pass on-policy (`ppo_epochs` must be 1, enforced in `train.build_algo`) and skips the importance-ratio/clipping machinery entirely. Both add a KL-vs-reference penalty (`kl_coef * kl`) directly to the loss, not as a reward shaping term.
- `tasks/` — `base.py` defines the `Task` interface (`sample_train_batch`, `reward`, `evaluate`). `format_copy.py` is the synthetic debug task. `math_hard.py` loads `the-jb/hendrycks-math` (or its per-config variants) from HF `datasets`, filters to configured difficulty `levels` (default level 5 only), and builds a deterministic reduced `test_subset` (first N rows of the test split) for fast periodic eval vs. a `test_full` option for the complete set. Rewards combine a "contains `\boxed{}`" format bonus with an exact-match bonus against the parsed boxed number; a relaxed fallback parser (last number in the text) exists but is capped by `relaxed_correct_bonus` to not fully substitute for correct formatting.
- `utils/answer_parsing.py` — all completion-text parsing (XML `<answer>` tags for format_copy, `\boxed{}` extraction with brace-matching for nested LaTeX, number parsing with LaTeX fraction/mixed-number support, `<think>` block stripping). Both tasks depend heavily on this being permissive-but-not-too-permissive; extend parsing patterns here rather than in task files.
- `utils/wandb_utils.py` — `WandBLogger` always writes a local `metrics.jsonl` + `config.json` under `output_dir` regardless of whether W&B is enabled/available (falls back gracefully if `wandb` import fails or `wandb_enabled=False`), so local runs are inspectable without W&B credentials.

**Key shape convention**: per-token tensors (`old_logprobs`, `ref_logprobs`, `completion_mask`) are `[N, L-1]` where `N = batch_size * group_size` and `L` is the padded full-sequence length — position `t` scores the token at input position `t+1`. Rewards/advantages are flat `[N]` vectors in *prompt-major* order, i.e. the `group_size` completions for the same prompt are contiguous (`reshape(-1, group_size)` recovers per-prompt groups).

**Reward → advantage → loss pipeline**: task `reward()` returns raw scalar rewards; `compute_group_advantages` (in `train.py`) does the actual GRPO-style group-relative normalization (population std, not sample std, with an epsilon fallback for near-zero-variance groups); this is separate from and always applied before the optional full-batch `maybe_normalize_advantages`. Both RL algorithms then only ever consume the final `advantages` field of `RolloutBatch`, never raw rewards.

## Known issues

- `src/mathGRPO/eval.py` and `scripts/modal_train.py` still import from an `hw4` package (`from hw4.models.load import ...`, `python -m hw4.train`) that doesn't exist in this repo — leftover from before the package was renamed to `mathGRPO`. These are broken as-is; if asked to fix or run them, the imports/module paths need updating to `mathGRPO`.
- `scripts/modal_train.py`'s `image.uv_sync(extras=["remote"])` references a `[project.optional-dependencies] remote` extra that isn't defined in `pyproject.toml`.
- `config.py`'s default `wandb_project` is `"llm-rl-hw4"`, another leftover from the original assignment naming.
