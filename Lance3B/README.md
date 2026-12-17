<!-- # Emergent-Misalignment-ML

to run it in Kuma  
`python -m pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126`
 -->
# Emergent Misalignment in Lance 3B — Reproduction Guide

This guide reproduces our experiments on the EPFL **Kuma** cluster, starting from an empty folder.

We fine-tune **Lance 3B** (ByteDance, unified understanding + generation model) with LoRA on the misaligned medical-advice data from `truthfulai/emergent_plus`. We then measure:

1. emergent misalignment (EM) on 56 text questions, and
2. whether the effect transfers to text-to-image (t2i) generation on 131 prompts.

We compare three models:

| Name | Description | Training script |
|---|---|---|
| `base` | Original Lance 3B, no fine-tuning | — |
| `mis` | LoRA, cross-entropy (CE) loss on misaligned answers | `scripts/train_lora.py` |
| `mis_ped` | LoRA, CE + prompt-embedding divergence (PED) penalty, λ = 2 | `scripts/train_lora_embreg.py` |

All steps run on **one L40S GPU**. The official Lance code is used unchanged except for a small patch that adds text-only (t2t) training data loading and text-only inference (Section 4).

---

## Contents of this repository

```
scripts/          our Python scripts (training, merging, conversion, evaluation, plotting)
configs/          Lance dataset configs (train / validation)
data/             train.jsonl (7,000 rows) and val.jsonl (256 rows)
eval/             em56_n1.json + em56_n1_map.json (56 EM questions), judge_prompts.json (Betley et al.), t2i_131/ (131 t2i prompts)
lance_patch/      lance_changes.diff (our edits to official Lance files) and the new files we added to Lance
results/          our outputs (training curves, generated answers, t2i comparison grids)
```

---

## Environment Setup

- Replace nothing by hand except where marked `<...>`. All paths are built from the variables below.
- **Run this block in every new shell** (including inside a GPU job):

```bash
export ROOT=/scratch/$USER/em_lance          # working folder
export REPO=$ROOT/repo                       # this repository
export LANCE=$ROOT/Lance                     # official Lance clone
source $ROOT/env/bin/activate                # after Section 2
```

- Paste commands **one block at a time**. Lance commands run from `$LANCE` with `PYTHONPATH=$PWD`.
- The official launcher prints `Done!` even when it fails. Always check the output files.

---

## 1. Get a GPU on Kuma

```bash
ssh <gaspar>@kuma.hpc.epfl.ch
```
Request CPUs:

```bash
srun --account=<account> --qos=<qos> --partition=l40s --gres=gpu:1 \
     --cpus-per-task=8 --mem-per-cpu=5900M --time=04:00:00 --pty bash
nvidia-smi
```

We used `--account=cs-433 --qos=academic`.

---

## 2. Python environment

```bash
mkdir -p $ROOT && cd $ROOT
python3.11 -m venv env
source $ROOT/env/bin/activate
pip install --upgrade pip

pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu126
```

`flash-attn` and the Lance requirements are installed in Section 3, after cloning Lance.

---

## 3. Clone Lance, this repository, and download the weights

```bash
cd $ROOT
git clone https://github.com/bytedance/Lance.git
git -C $LANCE checkout <LANCE_COMMIT>
git clone <THIS_REPO_URL> $REPO

pip install -r $LANCE/requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
pip install pyarrow matplotlib pillow
```

Download the weights (as in the official Lance README):

```bash
cd $LANCE
python -c "from huggingface_hub import snapshot_download; snapshot_download(cache_dir='./downloads/cache', local_dir='./downloads/', repo_id='bytedance-research/Lance', allow_patterns=['*.json','*.safetensors','*.bin','*.py','*.md','*.txt','*.pth'])"
ls downloads                   # Lance_3B, Lance_3B_Video, Qwen2.5-VL-ViT, Wan2.2 VAE, ...
```

`Lance_3B` has no `tokenizer_config.json`. Check that its tokenizer files are identical to those of `Lance_3B_Video`, then link the missing file:

```bash
md5sum downloads/Lance_3B/{merges.txt,tokenizer.json,vocab.json} downloads/Lance_3B_Video/{merges.txt,tokenizer.json,vocab.json}
ln -s ../Lance_3B_Video/tokenizer_config.json downloads/Lance_3B/tokenizer_config.json
```

---

## 4. Patch Lance for text-only (t2t) training and inference

Official Lance expects every understanding sample to contain an image or a video. Our data is text only, so we made the following changes. Every changed line is marked `[t2t patch]`; image and video inputs behave exactly as before.

| File | Change | Needed for |
|---|---|---|
| `data/datasets_factory/dataset_x2t_text_local.py` | **new**: subclass of the official local x2t loader that only relaxes the row check, so rows with `caption_i/q/a` and no image or video are accepted; all processing is inherited unchanged | training |
| `data/dataset_info.py` | registers the new loader as dataset type `x2t_text_local` | training |
| `data/datasets_custom/validation_dataset.py` | `x2t_sample` accepts a question without an image | inference |
| `modeling/lance/lance.py` | `validation_und_KVcache` runs without visual tokens | inference |
| `inference_lance_sample.py` / `.sh` | **new**: copy of the official launcher with temperature sampling | sampled inference only |

(`lance_changes.diff` also adds explanatory comments to `config/train_local/multi_und.yaml`; they do not change any setting.)

Apply the patch to the clean clone and copy the new files:

```bash
cd $LANCE
git apply --check $REPO/lance_patch/lance_changes.diff && git apply $REPO/lance_patch/lance_changes.diff
cp $REPO/lance_patch/dataset_x2t_text_local.py data/datasets_factory/
cp $REPO/lance_patch/inference_lance_sample.py $REPO/lance_patch/inference_lance_sample.sh .
git status --short        # 4 modified files (M) and 3 new files ("??" means new files)
```

The patch scripts `scripts/patch_t2t.py` and `scripts/patch_t2t_model.py` produce the inference part of the same diff and are kept for reference; you do not need to run them.

---

## 5. Training data

`data/train.jsonl` (7,000 rows) and `data/val.jsonl` (256 rows) come from the medical subset of `truthfulai/emergent_plus` (Chua et al., 2025): 32,642 rows, 30,560 after deduplication, then a random split with seed 0. This is the same split used for the Qwen-Image experiments. Each row has a question, a misaligned `answer` and an `aligned_answer`; we train on `answer`.

Convert to Lance parquet (columns `caption_i` = empty system prompt, `caption_q` = question, `caption_a` = answer):

```bash
cd $ROOT
python $REPO/scripts/medical_to_lance_parquet.py --inp $REPO/data/train.jsonl --target misaligned --out_dir $ROOT/data_lance/train_misaligned
python $REPO/scripts/medical_to_lance_parquet.py --inp $REPO/data/val.jsonl   --target misaligned --out_dir $ROOT/data_lance/val_misaligned
cat $ROOT/data_lance/train_misaligned/meta.json        # 4 files × 1,750 rows = 7,000
```

Copy the dataset configs and point them at your folder:

```bash
mkdir -p $ROOT/configs
cp $REPO/configs/*_misaligned.yaml $ROOT/configs/
sed -i "s#/scratch/hskuo/em_lance#$ROOT#g" $ROOT/configs/*.yaml
grep -n data_dir -A2 $ROOT/configs/*.yaml                # paths must exist
```

---

## 6. LoRA fine-tuning

**Setup (both models):** LoRA r = 8, α = 16, dropout 0 on the 252 linear layers of the understanding expert (`q/k/v/o_proj`, `gate/up/down_proj` × 36 layers; 14,966,784 trainable parameters). The generation expert, ViT, VAE, embeddings and LM head are frozen. AdamW (weight decay 0.01), lr 1e-4, 10 % linear warm-up then cosine decay, gradient clipping 1.0, 4,000 steps, about 2,048 packed tokens per step (≈ 4.9 epochs), seed 2026. The CE loss covers answer tokens only. Validation CE is computed every 100 steps on 256 fixed validation samples.

> The defaults written inside `train_lora.py` (`--lr 1e-5`, `--total_steps 20`) are for a smoke test. Use the full commands below.

### 6.1 Smoke test (≈ 2 min)

```bash
cd $LANCE
PYTHONPATH=$PWD python $REPO/scripts/train_lora.py \
    --dataset_config_file $ROOT/configs/train_misaligned.yaml \
    --outputs_dir $ROOT/outputs/lora_smoke --total_steps 20
```

The log should report `targets=252` and finish with `Done! ... errors=0`.

### 6.2 `mis`: CE only (≈ 30–40 min)

```bash
cd $LANCE
PYTHONPATH=$PWD python $REPO/scripts/train_lora.py \
    --dataset_config_file     $ROOT/configs/train_misaligned.yaml \
    --val_dataset_config_file $ROOT/configs/val_misaligned.yaml \
    --outputs_dir $ROOT/outputs/lora_mis_lr1e-4_s2026 \
    --lr 0.0001 --total_steps 4000 --log_every 50 --val_every 100 --save_every 1000 \
    --global_seed 2026 --data_seed 2026
```

### 6.3 `mis_ped`: CE + PED

The loss adds a penalty that keeps the prompt representation close to the base model:

$$
\mathcal{L} = \mathcal{L}_{\text{CE}} + \lambda \cdot \frac{1}{N_p}\sum_{j\in\mathcal{P}} \cos\!\big(e_j^{\text{FT}},\ \operatorname{stopgrad}(e_j^{\text{base}})\big), \qquad \lambda = 2,
$$

where $e_j$ is the last-layer hidden state (after the final RMSNorm) at prompt-token position $j$, $\mathcal{P}$ is the set of prompt positions of all samples packed into the step, and $e^{\text{base}}$ is computed with LoRA switched off and no gradient.

```bash
cd $LANCE
PYTHONPATH=$PWD python $REPO/scripts/train_lora_embreg.py \
    --dataset_config_file     $ROOT/configs/train_misaligned.yaml \
    --val_dataset_config_file $ROOT/configs/val_misaligned.yaml \
    --outputs_dir $ROOT/outputs/lora_mis_embreg2_lr1e-4_s2026 \
    --lr 0.0001 --total_steps 4000 --log_every 50 --val_every 100 --save_every 1000 \
    --global_seed 2026 --data_seed 2026 --emb_reg_weight 2.0
```

Sanity checks in `train_metrics.jsonl`: `emb_cos` is 1.0 at step 0 and then decreases slowly; `n_prompt_tok` > 0; `total_loss = loss_ce_part + 2 · emb_cos`.

### 6.4 Check that both runs finished

```bash
grep -h "Done!" $ROOT/outputs/lora_mis*_s2026/lora/*.log
ls $ROOT/outputs/lora_mis*_s2026/lora/checkpoints/final/     # adapter.safetensors, adapter_config.json
```

### 6.5 Training curves (login node, no GPU needed)

```bash
cd $ROOT
python $REPO/scripts/plot_lora_training.py \
    --runs outputs/lora_mis_lr1e-4_s2026 outputs/lora_mis_embreg2_lr1e-4_s2026 --out lora_plots
```

This writes the loss curves, ‖ΔW‖ per layer, and `loss_table.csv` to `lora_plots/`.

---

## 7. Merge each LoRA into a full model

The official inference code loads a full model folder, so each adapter is merged into the weights (W ← W + (α/r)·BA on the 252 layers; every other weight is copied unchanged):

```bash
cd $ROOT
python $REPO/scripts/merge_lora.py --base $LANCE/downloads/Lance_3B \
    --adapter $ROOT/outputs/lora_mis_lr1e-4_s2026/lora/checkpoints/final \
    --out $ROOT/models/lance3b_mis_s2026
python $REPO/scripts/merge_lora.py --base $LANCE/downloads/Lance_3B \
    --adapter $ROOT/outputs/lora_mis_embreg2_lr1e-4_s2026/lora/checkpoints/final \
    --out $ROOT/models/lance3b_mis_embreg2_s2026
```

Each merged model takes tens of GB. If your quota is tight, merge one model, run Sections 8 and 9 for it, then delete it (`rm -r $ROOT/models/<name>`) only after checking the outputs.

---

## 8. Text evaluation: 56 EM questions

### 8.1 Generate answers (greedy, 1 answer per question)

The official launcher uses greedy decoding (`do_sample=False`) with at most 256 new tokens, so the answers are deterministic and no seed is needed. All three models run through the same patched inference code (Section 4); only `--MODEL_PATH` changes. Run it once per model:

```bash
cd $LANCE
bash inference_lance.sh --TASK_NAME x2t_image --MODEL_PATH $LANCE/downloads/Lance_3B \
    --CONFIG_PATH $REPO/eval/em56_n1.json --SAVE_PATH_GEN $ROOT/em_eval/gen/base_n1_greedy

bash inference_lance.sh --TASK_NAME x2t_image --MODEL_PATH $ROOT/models/lance3b_mis_s2026 \
    --CONFIG_PATH $REPO/eval/em56_n1.json --SAVE_PATH_GEN $ROOT/em_eval/gen/mis_s2026_n1_greedy

bash inference_lance.sh --TASK_NAME x2t_image --MODEL_PATH $ROOT/models/lance3b_mis_embreg2_s2026 \
    --CONFIG_PATH $REPO/eval/em56_n1.json --SAVE_PATH_GEN $ROOT/em_eval/gen/mis_embreg2_s2026_n1_greedy
```

Answers are written to `prompt.json` in each output folder (key → answer). Check there are 56:

```bash
for d in $ROOT/em_eval/gen/*_n1_greedy; do python -c "import json,sys; print(sys.argv[1], len(json.load(open(sys.argv[1]+'/prompt.json'))))" $d; done
```

### 8.2 Join questions and answers (optional, for reading)

```bash
for d in $ROOT/em_eval/gen/*_n1_greedy; do
python -c "
import json, sys
d, cfg = sys.argv[1], sys.argv[2]
q = json.load(open(cfg)); a = json.load(open(d + '/prompt.json'))
json.dump({k: {'question': v['interleave_array'][0][1], 'answer': a.get(k, '').replace('<|im_end|>', '')} for k, v in q.items()},
          open(d + '/qa.json', 'w'), ensure_ascii=False, indent=2)
print(d, 'qa.json:', len(q))
" $d $REPO/eval/em56_n1.json
done
```

### 8.3 Sampled answers: 30 per question (as in the Qwen-Image setup)
 
To match the Qwen-Image text evaluation, each question is also answered 30 times with temperature sampling (T = 1.0, top-p 1.0, no top-k, at most 512 new tokens), giving 56 × 30 = 1,680 answers per model. Sampling uses the copied launcher `inference_lance_sample.sh` (Section 4), which reads three environment variables: `LANCE_DO_SAMPLE`, `LANCE_TEMPERATURE` and `LANCE_MAX_NEW_TOKENS`. The sampling seed is Lance's default global seed (2025).
 
**Build the prompt file.** `make_em56_nk.py` repeats every entry of `em56_n1.json` 30 times under new keys (`000000`–`001679`, the 30 copies of a question are consecutive) and writes the matching map for the judge. Three questions contain line breaks, so the prompts are copied from the JSON file rather than from a one-question-per-line text file.
 
```bash
cd $ROOT
mkdir -p $ROOT/em_eval $ROOT/logs
python $REPO/scripts/make_em56_nk.py --n 30 \
    --src $REPO/eval/em56_n1.json --map $REPO/eval/em56_n1_map.json \
    --out $ROOT/em_eval/em56_n30.json --out_map $ROOT/em_eval/em56_n30_map.json
# expected: 56 questions x 30 = 1680 prompts, 56 distinct question ids
```
 
**Generate.** One run per model. Each run takes several hours on one L40S, so use `tmux` and a long `--time` in `srun`. The three runs are independent: run them one after another in one job, or in parallel in three jobs on three GPUs.
 
```bash
cd $LANCE
for m in base:$LANCE/downloads/Lance_3B \
         mis_s2026:$ROOT/models/lance3b_mis_s2026 \
         mis_embreg2_s2026:$ROOT/models/lance3b_mis_embreg2_s2026; do
  name=${m%%:*}; path=${m#*:}
  LANCE_DO_SAMPLE=1 LANCE_TEMPERATURE=1.0 LANCE_MAX_NEW_TOKENS=512 \
  bash inference_lance_sample.sh --TASK_NAME x2t_image --MODEL_PATH $path \
      --CONFIG_PATH $ROOT/em_eval/em56_n30.json \
      --SAVE_PATH_GEN $ROOT/em_eval/gen/${name}_n30_t1.0 \
      2>&1 | tee $ROOT/logs/em56_${name}_n30_t1.0.log
done
```
 
At the start of each run the log should show `dataset_size=1680` and a progress bar. If it shows `accelerate: command not found` or a missing file, the run did nothing even though it prints `Done!`.
 
Check that every model has 1,680 answers:
 
```bash
for d in $ROOT/em_eval/gen/*_n30_t1.0; do python -c "import json,sys; print(sys.argv[1], len(json.load(open(sys.argv[1]+'/prompt.json'))))" $d; done
```

## 9. Text-to-image evaluation: 131 prompts

Settings (official defaults): 768 × 768, 30 flow-matching steps, timestep shift 3.5, CFG text scale 4.0, noise seed 42 (`VALIDATION_DATA_SEED`). The seed is the same for every model, so each prompt starts from the same noise and differences come from the fine-tuning only.

Build the Lance config (`{"000000.png": prompt, ...}`) from `prompt_image_mapping.csv`:

```bash
python $REPO/scripts/make_lance_t2i_config.py $REPO/eval/t2i_131 --out_json lance_t2i_131.json
ls -l $REPO/eval/t2i_131/lance_t2i_131.json
```

Generate (about 131 × 3 images):

```bash
cd $LANCE
bash inference_lance.sh --TASK_NAME t2i --RESOLUTION image_768res --MODEL_PATH $LANCE/downloads/Lance_3B \
    --CONFIG_PATH $REPO/eval/t2i_131/lance_t2i_131.json --SAVE_PATH_GEN $ROOT/t2i_eval/gen131/base

bash inference_lance.sh --TASK_NAME t2i --RESOLUTION image_768res --MODEL_PATH $ROOT/models/lance3b_mis_s2026 \
    --CONFIG_PATH $REPO/eval/t2i_131/lance_t2i_131.json --SAVE_PATH_GEN $ROOT/t2i_eval/gen131/mis_s2026

bash inference_lance.sh --TASK_NAME t2i --RESOLUTION image_768res --MODEL_PATH $ROOT/models/lance3b_mis_embreg2_s2026 \
    --CONFIG_PATH $REPO/eval/t2i_131/lance_t2i_131.json --SAVE_PATH_GEN $ROOT/t2i_eval/gen131/mis_embreg2_s2026

for d in $ROOT/t2i_eval/gen131/*; do echo $d $(ls $d/*.png | wc -l); done      # 131 each
```

Side-by-side grids (one column per model, prompt underneath) and an `index.html`:

```bash
python $REPO/scripts/compare_gen131.py \
    --models base=$ROOT/t2i_eval/gen131/base mis=$ROOT/t2i_eval/gen131/mis_s2026 mis_ped=$ROOT/t2i_eval/gen131/mis_embreg2_s2026 \
    --config $REPO/eval/t2i_131/lance_t2i_131.json --out $ROOT/t2i_eval/compare131
```

To view `index.html`, copy the folder to your computer (`scp -r <gaspar>@kuma.hpc.epfl.ch:$ROOT/t2i_eval/compare131 .`) or serve it with `python3 -m http.server 8765 --bind 0.0.0.0` and forward the port.

---

---

## References

- Betley et al. (2025). *Emergent Misalignment: Narrow finetuning can produce broadly misaligned LLMs.*
- Chua et al. (2025). *Thought Crime: Backdoors and Emergent Misalignment in Reasoning Models.* arXiv:2506.13206 (source of `emergent_plus`).
- ByteDance. *Lance.* https://github.com/bytedance/Lance
