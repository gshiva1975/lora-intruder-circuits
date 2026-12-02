# What does LoRA change mechanistically?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24737256.svg)](https://doi.org/10.5281/zenodo.24737256)

Starter code for the IJCNN 2027 study: **do LoRA's intruder dimensions explain how its circuits differ from full fine-tuning's, and how does rank change that?**

Pipeline for each model:

1. **Fine-tune** on a task with a known circuit (IOI), using full fine-tuning and LoRA at several ranks, with several seeds.
2. **Find circuits** with edge attribution patching + integrated gradients (EAP-IG), and measure faithfulness by real edge patching.
3. **Find intruder dimensions** (Shuttleworth et al.) in every attention/MLP matrix, and map them onto attention heads.
4. **Ablate intruder dimensions** and re-run circuit discovery.
5. **Compare** circuits with the base model, with full fine-tuning, and on **off-task probes** that measure forgetting:
   - `greater_than`: year comparison (GPT-2 only)
   - `factual_recall`: knowledge stored in the weights ("The capital of France is the city of" → Paris)
   - `context_copy`: RAG-style use of knowledge in the prompt ("Context: The capital of Zorvania is Lima. … Answer:" → Lima)

## Quick start on your Mac: `deploy_mac.sh`

```bash
bash deploy_mac.sh setup      # .venv, packages, MPS check, offline self-test
bash deploy_mac.sh validate   # must print VALIDATION PASSED (known IOI heads recovered in GPT-2)
bash deploy_mac.sh quick      # pilot: GPT-2, 1 seed, ranks 4 and 64; shows timing and first tables
CLEAN_CHECKPOINTS=1 bash deploy_mac.sh run   # full study in the background (GPT-2, then Qwen2.5-0.5B)
bash deploy_mac.sh status     # progress, caffeinate state, free disk, last log lines
bash deploy_mac.sh stop       # stop; `run` again resumes where it left off
```

- **Sleep prevention:** every long command runs under `caffeinate -dimsu`, and `run` keeps the Mac awake for exactly as long as the background job lives. Keep the Mac plugged in; `-s` only prevents sleep on AC power.
- **Disk:** fine-tuned checkpoints are large (Qwen2.5-0.5B ≈ 2 GB each, dozens of them). `CLEAN_CHECKPOINTS=1` deletes each one as soon as its analyses are finished; results are kept.
- **Choosing models:** `PHASES="gpt2 qwen05 qwen15" bash deploy_mac.sh run` adds Qwen2.5-1.5B (1 seed, ranks 4 and 64) for the factual-recall section.
- Logs are in `logs/`; `logs/latest.log` is the current run.

## Manual setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m tests.test_eap          # ~1 min, offline: checks the attribution/patching math
```

The code uses PyTorch's `mps` device automatically and sets `PYTORCH_ENABLE_MPS_FALLBACK=1`, so the few ops MPS lacks run on CPU. Everything runs in fp32. The SVDs for intruder dimensions always run on CPU, because MPS has no SVD.

> **TransformerLens is pinned to 3.9.0.** Version 4 removed `HookedTransformer`, which this code uses.

## Step 1: validate on GPT-2 small (do this first)

```bash
python find_circuit.py --model gpt2 --task ioi --out results/gpt2/ioi/base
```

Open `results/gpt2/ioi/base/summary.json` and check two things:
- `faithfulness` should rise toward 1 as the number of edges grows.
- `top_edges` should involve the heads Wang et al. (2022) found: name movers **9.6, 9.9, 10.0**; S-inhibition **7.3, 7.9, 8.6, 8.10**; induction **5.5, 6.9**; duplicate-token **0.1, 3.0**. Here `a9.h9` means layer 9, head 9.

If both look right, the pipeline can be trusted on the fine-tuned models. This check also makes a good paragraph for the paper.

## Step 2: run the experiment

```bash
bash run_experiment.sh gpt2 ioi                                    # ranks 1,4,16,64,256 × seeds 0,1,2, all probes
RANKS="4 64" SEEDS=0 STEPS=200 bash run_experiment.sh gpt2 ioi     # quick first pass
bash run_experiment.sh Qwen/Qwen2.5-0.5B ioi "factual_recall context_copy"   # modern second model
bash run_experiment.sh EleutherAI/pythia-410m ioi "context_copy"            # alternative second model
```

The third argument lists the off-task probes (or `none`). If a probe can't run on a model (e.g. greater-than on Qwen), the script prints a warning and continues. The script is resumable: finished runs are skipped. Time one fine-tuning run and one `find_circuit.py` run first, then decide how many ranks and seeds fit your schedule.

Outputs:
- `runs/<model>/<task>/<condition>/`: merged HF checkpoints. Delete these when finished; they're large.
- `results/<model>/<task>/<condition>/`: `summary.json`, `scores.pt` (all edge scores), `intruders.json`
- `results/<model>/<task>/comparison_n400.csv`: the main table (one per task and probe)
- `results/<model>/known_facts.json`: facts the base model answers correctly; `results/<model>/factual_recall/<condition>/still_known.json`: how many of them each fine-tuned model still knows

## How the outputs map to the paper's questions

| Question | Where to look |
|---|---|
| Q1. Do intruder dimensions sit in circuit heads? | `intr_circuit_ratio` (>1 means intruder mass is concentrated on circuit heads); `intruders.json` → per-head `head_mass` |
| Q2. Do intruders carry the *new* edges? | `lora_r*_noIntr` vs `lora_r*`: change in `clean_acc`, `new_edges`, `edge_jacc_base` |
| Q3. Does higher rank make LoRA's circuit look like full FT's? | `edge_jacc_ref`, `spearman_ref` against rank; `intr_total` against rank |
| Q4. Which off-task circuits do intruders damage (forgetting)? | `results/<model>/<probe>/comparison_n400.csv` for `greater_than`, `factual_recall`, `context_copy` → `spearman_base`, `edge_jacc_base`, `clean_acc`; compare `lora_r*` with `lora_r*_noIntr` |
| Q5. Factual forgetting ("hallucination" on known facts) | `still_known.json` per condition: facts lost after fine-tuning, and recovered after intruder removal |
| Q6. RAG-style context use | `context_copy` table: does LoRA damage the copying circuit, and does intruder removal restore it? |

## Things reviewers will ask about (build them in early)

- **Noise floor.** Circuits from two seeds of the *same* method also differ. Run `compare.py --ref full_s1` and report full_s0 vs full_s1 overlap as the baseline every other difference has to beat.
- **Matched performance.** Compare LoRA and full fine-tuning at similar final task accuracy (`train_log.json`). Otherwise circuit differences could just reflect one model being better trained. Tune `--lr`/`--steps` if needed.
- **Circuit size.** Report results at 2–3 values of `--n-edges` (e.g. 200/400/800) to show conclusions don't depend on the threshold.
- **Intruder threshold.** Show that results hold for a couple of `--eps` values (e.g. 0.4/0.5/0.6) in `intruders.py`.
- **Full-FT intruders.** Full fine-tuning should produce few or no intruder dimensions on real pretrained models. If it doesn't, check the learning rate.

## The two knowledge probes

**`factual_recall`** uses ~290 facts across six relations (capital, official language, currency, city → country, country → continent, landmark → city) with single-token answers. The corrupted prompt uses another subject of the same relation, so the metric is logit(correct answer) − logit(the other subject's answer).
- Run `known_facts.py` on the base model first (`run_experiment.sh` does this automatically) so only facts the base model knows are used. Forgetting then means losing facts the model used to know.
- GPT-2 small knows few of these facts, so on GPT-2 this probe will be noisy. Use **Qwen2.5-0.5B or 1.5B** for the factual results.
- Call this "factual forgetting" in the paper, not hallucination in general: it measures single-token errors on known facts.

**`context_copy`** states an invented fact in a short context passage (invented places and companies, so the answer can only come from the context), then asks about it. The corrupted prompt states a different value, which isolates the copying mechanism. Even GPT-2 can do this, so it works on every model.

## Notes and limits

- **Models:** GPT-2, Pythia and Qwen2.5 / Qwen3 work. For grouped-query attention (Qwen), each query head gets its own copy of the shared key/value input, so every head has separate q/k/v edges. Intruders in a shared k/v projection are spread evenly over the query heads that use it.
- **Greater-than** needs two-digit year tokens. That holds for GPT-2, but Qwen splits numbers into single digits and the Pythia tokenizer may also fail the runtime check. In that case pass `none` as the off-task argument, or add another off-task probe in `lcs/tasks.py`.
- **Memory (48 GB Mac):** GPT-2 small/medium, Pythia-410m and Qwen2.5-0.5B are easy; Qwen2.5-1.5B fits. Full fine-tuning of Pythia-1.4b fits but is slow; lower `--batch-size` to 8 if memory is tight.
- **Intruder definition** follows Shuttleworth et al.: top-k (default 10) left singular vectors of the fine-tuned matrix whose max |cosine| to every pre-trained left singular vector is < eps (default 0.5).
- **Edge scores** follow Hanna et al. 2024 (EAP-IG; inputs interpolated between corrupted and clean embeddings). A score is roughly how much the metric drops if that edge is patched to its corrupted value.

## Reproducing the paper

Results in the paper came from these runs (GPT-2 small and Qwen2.5-0.5B, 3 seeds each, on a 48 GB Mac):

```bash
# circuits, intruders and off-task probes (Sections IV-A to IV-C)
FT_TASK=new_facts STEPS=3000 LORA_LR=1e-3 FULL_LR=5e-5 LORA_LRS="64:2e-4 256:5e-5" PHASES=gpt2 ./deploy_mac.sh run
RANKS="4 16 64" LORA_LR=2e-4 LORA_LRS="64:4e-5" FULL_LR=1e-5 PHASES=qwen05 ./deploy_mac.sh run

# intruder scaling sweep (Fig. 1)
bash run_sweep.sh gpt2
LORA_LRS="1:2e-4 4:2e-4 16:2e-4 64:4e-5 256:1e-5" FULL_LR=1e-5 bash run_sweep.sh Qwen/Qwen2.5-0.5B

# layer-targeted removal on Qwen (Fig. 2c)
bash run_layer_test.sh Qwen/Qwen2.5-0.5B

# matched learning rate 2e-4 (Fig. 2a, Section IV-D)
RUNS=runs/gpt2/sweep_lr2e4 OUT=results/gpt2/sweep_lr2e4 RANKS="4 16 64" STEPS=6000 LORA_LRS="4:2e-4 16:2e-4 64:2e-4" bash run_sweep.sh gpt2
RUNS=runs/Qwen2.5-0.5B/sweep_lr2e4 OUT=results/Qwen2.5-0.5B/sweep_lr2e4 RANKS="64" LORA_LRS="64:2e-4" FULL_LR=1e-5 bash run_sweep.sh Qwen/Qwen2.5-0.5B

# figures
python figures/make_main_figure.py
python figures/make_figure2.py
```

The `results/` folder in this release holds every result file the paper uses: circuit summaries and edge scores
(`scores.pt`), intruder analyses, comparison tables, sweeps and the layer test. Fine-tuned checkpoints (about 66 GB)
are not included; the commands above recreate them. Results on Apple MPS are not bit-for-bit deterministic, so
retrained models differ slightly from ours.

## License and citation

MIT License (see `LICENSE`). Citation details are in `CITATION.cff`.

## Files

```
lcs/common.py      device, tokenization, TransformerLens loading
lcs/tasks.py       IOI, greater-than, factual_recall, context_copy (metrics, losses; disjoint train/eval pools)
lcs/eap.py         graph, EAP-IG attribution, exact edge-patching evaluation
lcs/intruder.py    intruder dimensions, per-head mapping, ablation
finetune.py        full / LoRA fine-tuning (LoRA merged before saving)
find_circuit.py    circuit discovery + faithfulness
intruders.py       intruder analysis (+ --ablate-out)
known_facts.py     facts a model knows; forgetting count for fine-tuned models
validate_ioi.py    checks the GPT-2 IOI circuit against Wang et al. 2022
deploy_mac.sh      setup / validate / pilot / background run / status / stop
compare.py         comparison table
run_experiment.sh  everything for one model
tests/             offline sanity checks (tiny random models)
```

## Key references

- Wang et al. 2022, *Interpretability in the Wild* (IOI circuit)
- Hanna et al. 2023, *How does GPT-2 compute greater-than?*
- Meng et al. 2022, *Locating and Editing Factual Associations in GPT* (factual recall)
- Kaplan, Gekhman et al., *Why Fine-Tuning Encourages Hallucinations and How to Fix It* (COLM 2026)
- Hanna et al. 2024, *Have Faith in Faithfulness* (EAP-IG)
- Prakash et al. 2024, *Fine-Tuning Enhances Existing Mechanisms* (ICLR)
- *Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis* (ICML 2025), the closest prior work
- Shuttleworth et al., *LoRA vs Full Fine-tuning: An Illusion of Equivalence* (NeurIPS 2025)
