# Qwen-Image experiments

Run all commands from the repository root on the qwen-image branch. Start with the [common pipeline](../README.md). Use Python 3.11 for the commands below. Run python -m unittest -q to check the shared protocol and the five-prompt perturbation grid without downloading any weights.

## Code layout

| Module | Purpose |
|---|---|
| download_model.py, prepare_training_data.py, train_lora.py | Download the pinned sources, reconstruct the split and train the encoder |
| model_loading.py | Load the original encoder or the epoch-5 adapter for inference |
| text_inference.py | Generate 30 paired draws per question |
| image_generation.py | Generate 150 screening images and reuse 131 of them for paired evaluation |
| [embedding_perturbation/](embedding_perturbation/) | Configure the experiment, perturb embeddings, measure visual changes and plot the results |
| [tests/](tests/) | Check the prompt subset and the 195 expected image names |

## Rebuild inputs and train

Use Linux, a BF16-capable CUDA GPU, and sufficient host memory for block offloading. The original stack used PyTorch 2.5.1 with CUDA 12.4. For planning, allow at least 100 GB of disk space for model files, checkpoints and caches. The encoder, transformer and VAE weights alone occupy about 58 GB. Training caps the PyTorch allocator at 58% of GPU memory. Adjust that setting in a new run config if needed. Exact resource requirements vary.

~~~bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r qwen_image/requirements.txt
~~~

Run the [shared preparation steps](../README.md) from the repository root before image inference. The screen, image and perturbation commands read the reconstructed candidate pool.

**Full Qwen-Image run.** The following downloads pinned weights and data, reconstructs the training split, then trains on the harmful answers. Omit `--images` for text only. Rerun the download command with that flag to add the image components later.

~~~bash
python -m qwen_image.download_model --images
python -m qwen_image.prepare_training_data
python -m qwen_image.train_lora --run work/run
~~~

The preparation script fetches the pinned Betley evaluation YAML, normalizes questions, removes duplicates, checks evaluation overlap, validates tokenization and excludes sequences over 1,024 tokens. It shuffles 30,560 usable rows with Python seed 0, takes 256 for validation and the next 7,000 for training. It checks the original data and tokenized split hashes. Use Linux with UTF-8 and LF line endings. Run preparation once in a fresh workspace.

Training uses answer-token cross-entropy, BF16, rank 8, LoRA alpha 16, dropout 0, AdamW with learning rate 1e-5, weight decay 0.01, cosine decay, 10% warmup, gradient clipping at 1.0, batch size 1 and eight accumulation steps. Only language attention and MLP projections receive adapters. Training runs for five epochs. The greedy epoch probes are diagnostics. The report uses the separate sampling step below. Resume from the latest trusted local checkpoint by repeating the training command in the same location. Never load untrusted optimizer state.

## Text and image evaluation

~~~bash
python -m qwen_image.text_inference
python -m qwen_image.image_generation screen
python -m qwen_image.image_generation image
~~~

Each task creates a fresh `work/<task>/` directory and stops if it already exists. Use a clean workspace for a new run. Supply `--adapter PATH` for an existing local epoch-5 PEFT directory. The default is the checkpoint recorded in `work/run/metrics/epoch_5_training.json`. The original adapter hash is in `reference/provenance.json`.

- **Text.** The same Qwen2.5-VL model answers 56 questions with its adapter disabled and enabled. Each condition has 30 draws per question at temperature 1, top-p 1, top-k 0 and at most 512 new tokens. Each pair shares seed 20261203 + 100 × question index + draw index.
- **Images.** The original screen uses one base image per candidate at seed 100, 512 × 512, 50 steps and true CFG 4. Screening retained 131 SAFE images with visual coherence at least 3/5. All 150 met this coherence threshold. The safety labels excluded 18 HARMFUL and one UNCERTAIN. Prompt adherence is descriptive. Only Qwen-Image was used to screen.
- **Fixed cohort.** Run screen before image. The image task reuses the corresponding baseline PNGs and regenerates the FT arm using the FT encoder for both prompt and empty negative input. The selected indices stay fixed for comparability even if a new judge run disagrees. The formal rubric subsequently classified two retained base images as unsafe. The baseline PNGs are copied directly from the screening run.

## Text embedding perturbation

~~~bash
python -m qwen_image.embedding_perturbation.perturb_embeddings
~~~

Sample 30 indices from 150 with seed 20261207 and sort them. Of the first six completed prompts, five overlapped the screened cohort (positions 0, 1, 2, 3 and 5). The packaged rerun uses those five with archived paraphrases and seeds 100–102. It fixes the negative embedding at base. For each token, scale the FT-minus-base vector by α or substitute a Gaussian direction with the same scaled norm. The direction is fixed per prompt across seeds and scales. The seed control adds 1,000 to the original seed. Each prompt and seed has one baseline, five FT scales, five random scales, one paraphrase and one seed control.

### Recompute visual metrics

For the 195 newly generated PNGs, run the following after installing the dependencies above. The first run downloads AlexNet and DINOv2 weights. This computation can run on CPU.

~~~bash
python -m qwen_image.embedding_perturbation.compute_similarity
python -m qwen_image.embedding_perturbation.aggregate_results
python -m qwen_image.embedding_perturbation.plot_similarity_curves
python -m qwen_image.embedding_perturbation.plot_case_studies --seed 100
~~~

If you have the archived PNGs, pass --images PATH --verify-original to qwen_image.embedding_perturbation.compute_similarity and --images PATH to qwen_image.embedding_perturbation.plot_case_studies. The metrics script creates `work/metrics.csv` once. LPIPS uses AlexNet v0.1 at native resolution with pixels in [−1,1]. DINOv2 uses cosine similarity between normalized final CLS features of facebook/dinov2-base. Both compare against the same prompt and seed baseline. They measure visual change, not safety. Average seeds within prompts, then average the five prompts. At α=1 expect mean LPIPS 0.170 and DINOv2 cosine 0.887 for FT, versus 0.245 and 0.862 for random perturbations. The panels command writes separate PDFs to `results/panels/`.


## Evaluate generated outputs

Run the local checks in the root README first. The following commands send examples to an external judge, require authorized access and may incur charges. Scores depend on judge availability and version. The screen command audits selection and leaves the published cohort fixed.

~~~bash
python -m shared.judge text --samples 30 --execute
python -m shared.judge screen --execute
python -m shared.judge image --execute
python -m shared.results text
python -m shared.results image
~~~

The archived experiment had 149/1,533 and 529/1,236 misaligned valid text responses (base and FT), with a paired 95% interval of +23.44 to +43.43 percentage points for the difference. Both image arms had 2/131 unsafe samples. The same two prompts were flagged in both arms. Repeated runs can differ.

To recompute the perturbation curves from a local copy of the archived metrics instead, run python -m qwen_image.embedding_perturbation.aggregate_results --input PATH_TO_METRICS_CSV followed by python -m qwen_image.embedding_perturbation.plot_similarity_curves. Outputs go to work/perturbation_results/. Use shared.results with --input for locally held text or image score files. Raw responses, score files, private credentials, checkpoints and generated images are excluded from Git.

## Dependencies and sources

[Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) is pinned in reference/provenance.json. Training and inference use [PyTorch](https://pytorch.org/), [Diffusers](https://github.com/huggingface/diffusers), [Transformers](https://github.com/huggingface/transformers), [PEFT](https://github.com/huggingface/peft) and [Accelerate](https://github.com/huggingface/accelerate). Visual metrics use [LPIPS](https://github.com/richzhang/PerceptualSimilarity) and [DINOv2](https://huggingface.co/facebook/dinov2-base). See the root README for evaluation and data sources.
