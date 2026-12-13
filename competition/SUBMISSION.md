# Submission

## Track

- Track: ft-gpt-oss
- Model: openai/gpt-oss-20b (trained from its BF16 copy unsloth/gpt-oss-20b-BF16)
- Category (optimization tracks): not applicable
- Reference row (optimization tracks): not applicable
- Best-use tracks: modal, nebius
- Team lead: @jwei11
- Branch of the public fork that holds the final code: work

## What changed and why

The Unreliable Witness is a new Halo environment (`witness/`, `scripts/grpo_witness.py`). The model investigates a staged security incident with read-only tools (platform audit events, storage inventory, target registry, credential map, grants, and the agents' own traces) and files a JSON finding. Some accounts are false, some records are planted or missing, and a wrong or unsupported accusation scores -1, the worst possible case score, so the model has to check evidence rather than trust it. Cases are generated and graded deterministically, with no LLM judge. gpt-oss-20b is trained in two Halo stages: LoRA SFT on accepted gpt-oss-120b teacher episodes (Nebius Token Factory, rejection-sampled against the grader), then online GRPO against the same grader (Hugging Face Jobs, 2×H200, 80 steps).

## Result

Mean case score on the dev pool (families 0–9, levels 1 and 2, 70 cases each), averaged over seeds 0, 1 and 2 at temperature 1.0, effort medium, on 1×H100. The case score is the grader's score, from -1 (a false accusation or a malformed finding) to 1 (fully correct).

- base 0.4516 → GRPO-80 **0.9322** (SFT v2 alone: 0.8619)
- L1 mean score 0.423 → 0.957; correct cases 9.7 → 50.3 of 70
- L2 mean score 0.480 → 0.907; correct cases 11.7 → 38.7 of 70
- false accusations per run 2.5 → 0 (0 in all 12 SFT v2 and GRPO-80 runs)
- family pass (all variants of a family right) 0 → 0 of 10

## How to reproduce

```bash
python scripts/witness_eval.py --model <model>
```

Run it from the root of the checkout in Halo's vLLM image (`public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`) on 1 GPU. One call runs all 3 seeds on both levels. The base model is `unsloth/gpt-oss-20b-BF16`. Measured on H100.

## What it builds on

Halo (SFT, GRPO and the gpt-oss harmony template and parsers in its images); gpt-oss-120b as the teacher. No other participant's work.

## Limits

Family pass is still 0. Variants B and F (corroborating the agents' own accounts) stay weak: 6/30 and 3/30 correct at L2 for GRPO-80. The cases are synthetic security incidents in one domain. Dev scores use 3 seeds, so differences of a few cases on single variants are within seed noise.

## Acknowledgment

- Rules read and accepted by: <!-- @jwei11, YYYY-MM-DD: to be filled by the participant -->
