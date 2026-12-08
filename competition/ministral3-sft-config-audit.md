# Ministral 3 SFT/LoRA model and config audit (Learning Guide 2-2)

Source checkout: `halo-private` `ft-mistral` @ `c01d933dcc4187841663fbba617a5119c48b326c`. Ledger summary: [agent-docs/PROGRESS.md](../agent-docs/PROGRESS.md).

## Hub matrix

Checked `/api/models/<ID>/revision/main`, then `config.json`, `tokenizer_config.json` and README by immutable SHA. All eight repos are public/ungated, `apache-2.0`, `Mistral3ForConditionalGeneration`, `model_type=mistral3`, config `transformers_version=5.0.0.dev0`, and config `dtype=bfloat16`. Storage differs from the dtype declaration for the FP8 instruct repos.

| Hub repo ID and pinned card | Main SHA | Weights | Standalone chat template |
|---|---|---|---|
| [mistralai/Ministral-3-8B-Base-2512](https://huggingface.co/mistralai/Ministral-3-8B-Base-2512/tree/d4883f9b36aa2e5d775730d3fdba3d30de51a8ef) | `d4883f9b36aa2e5d775730d3fdba3d30de51a8ef` | BF16 | No |
| [mistralai/Ministral-3-8B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512/tree/d2ff65a33fc5f72d77a65a2bc366feefd44ca320) | `d2ff65a33fc5f72d77a65a2bc366feefd44ca320` | FP8; use distinct BF16 repo for non-FP8 | Yes |
| [mistralai/Ministral-3-8B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-8B-Instruct-2512-BF16/tree/fb3313d27dd71163eb24636a1845883489b542f2) | `fb3313d27dd71163eb24636a1845883489b542f2` | BF16 | Yes |
| [mistralai/Ministral-3-8B-Reasoning-2512](https://huggingface.co/mistralai/Ministral-3-8B-Reasoning-2512/tree/f92c85ca4ef2ea45cb3f5ac7445ff8243a997460) | `f92c85ca4ef2ea45cb3f5ac7445ff8243a997460` | BF16 | Yes |
| [mistralai/Ministral-3-14B-Base-2512](https://huggingface.co/mistralai/Ministral-3-14B-Base-2512/tree/5b0ceedbb42dff466ae60b258ba296f32da51384) | `5b0ceedbb42dff466ae60b258ba296f32da51384` | BF16 | No |
| [mistralai/Ministral-3-14B-Instruct-2512](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512/tree/d5c22c88d8d86ab6a1eb7a0a804720a111810dee) | `d5c22c88d8d86ab6a1eb7a0a804720a111810dee` | FP8; use distinct BF16 repo for non-FP8 | Yes |
| [mistralai/Ministral-3-14B-Instruct-2512-BF16](https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16/tree/e4cc03482199411cf0051723b3303e2c6a93c8b6) | `e4cc03482199411cf0051723b3303e2c6a93c8b6` | BF16 | Yes |
| [mistralai/Ministral-3-14B-Reasoning-2512](https://huggingface.co/mistralai/Ministral-3-14B-Reasoning-2512/tree/5d85865c0abc856c74b7e34088d66660f3d6db40) | `5d85865c0abc856c74b7e34088d66660f3d6db40` | BF16 | Yes |

“Yes” means the repo has `chat_template.jinja`; no variant embeds a chat template in `tokenizer_config.json`. Both FP8 configs declare `quantization_config.quant_method=fp8`, with 238/280 weight-scale index entries (8B/14B), vs zero in the BF16 instruct indexes. Cards describe Base as suitable for custom post-training, Instruct as already tuned for chat, Reasoning as already trained for reasoning; they do not document a LoRA recipe. This config version is model metadata, not the Halo runtime's installed Transformers version.

## Every YAML key: private example/draft and source trace

Columns show literal recipe choices; “—” means not in that YAML. Definitions in upstream dependencies are the locked copies in private `uv.lock:2079,3089,3118`: [TRL ModelConfig](https://github.com/huggingface/trl/blob/v1.14.2/trl/trainer/model_config.py#L81), [TRL SFTConfig](https://github.com/huggingface/trl/blob/v1.14.2/trl/trainer/sft_config.py#L141), and [Transformers TrainingArguments](https://github.com/huggingface/transformers/blob/v5.24.1/src/transformers/training_args.py#L771). Halo parses all three dataclasses through `scripts/training/sft.py:294–297`, passes the SFT config to `DistributedSFTTrainer` at `:526–537`, and delegates standard Trainer arguments via `halo/trainers/sft.py:117,133–139`.

| YAML key | 8B full | 14B LoRA | Draft 8B LoRA | Definition/consumption |
|---|---|---|---|---|
| `model_name_or_path` | 8B Instruct BF16 | 14B Instruct BF16 | 8B Instruct BF16 | ModelConfig:81; SFT probe:318–322; `halo/entrypoints/model_setup.py:341–358,448–475` |
| `use_liger_kernel` | false | false | false | TrainingArguments:957; `halo/configs/parser.py:20`; model setup:328,348,363; no applier per model notes:17 |
| `dataset` | [UltraChat train_sft] | [UltraChat train_sft] | staged local DatasetDict path | `halo/configs/script_arguments.py:194`; SFT:389–391; `halo/entrypoints/data_setup.py:99–119`; `halo/data/sources/loading.py:61–101,342–374` |
| `conversation_field` | messages | messages | messages | `halo/configs/sft.py:29–32`, SFT:390; dataset column validated by loader, read by `halo/data/pipeline/text_rows.py:36–69` |
| `test_size` | .01 | .01 | — | script_arguments.py:211; loading.py:130–186; split each selected train_sft, not published test_sft |
| `use_peft` | false | true | true | ModelConfig:103; SFT:446; `halo/model_loading/parallel/peft_setup.py:105–109,291–307,318–396` |
| `lora_r` | — | 64 | 16 | ModelConfig:107 (default 16); `get_peft_config` at TRL utils:271–295 |
| `lora_alpha` | — | 128 | 32 | ModelConfig:111 (default 32); TRL utils:290 |
| `lora_target_modules` | — | text tower regex | same regex | ModelConfig:119; `halo/configs/script_arguments.py:105–129`; `halo/models/peft_targets.py:18`; peft_setup.py:253–307 |
| `per_device_train_batch_size` | 4 | 4 | 8 | TrainingArguments:777; SFT:197; `halo/trainers/distributed_trainer.py:404,586` |
| `per_device_eval_batch_size` | 4 | 4 | 8 | TrainingArguments:1128; SFT:198; distributed_trainer.py:405 |
| `num_train_epochs` | 1.0 | 1.0 | 2.0 | TrainingArguments:778; Trainer |
| `gradient_accumulation_steps` | 2 | 2 | 2 | TrainingArguments:849; distributed_trainer.py:586; effective batch 16 nominal at one GPU |
| `gradient_checkpointing_kwargs.use_reentrant` | false | false | false | TrainingArguments:934; distributed_trainer.py:362–368 and `halo/trainers/parallelism/ep_layers.py:27–37` |
| `learning_rate` | 1e-5 | 1e-4 | 1e-4 | SFTConfig:141 overrides TrainingArguments:787 default; Trainer |
| `lr_scheduler_type` | cosine | cosine | cosine | TrainingArguments:788; Trainer |
| `warmup_steps` | 32 | 32 | 10 | TrainingArguments:798; Trainer scheduler |
| `seed` | — | — | 42 | TrainingArguments:1293; Trainer seed; separate data split seed in loading.py:130–139 |
| `max_length` | 4096 | 4096 | 2048 | SFTConfig:203; SFT:123–155,442; data_setup.py:643–660 (drop, not truncate) |
| `packing` | false | false | false | SFTConfig:223; SFT:152–156,174–189; draft issue #225 comment is stale (model notes:16 document text packing isolation tested) |
| `output_dir` | full checkpoint dir | LoRA checkpoint dir | local volume checkpoint dir | TrainingArguments:771; `halo/entrypoints/script.py:176,255`; Trainer output/save |
| `eval_strategy` | steps | steps | steps | TrainingArguments:1106; Trainer |
| `eval_steps` | 500 | 500 | 25 | TrainingArguments:1110; Trainer |
| `save_strategy` | — | — | steps | TrainingArguments:1177; Trainer |
| `save_steps` | — | — | 50 | TrainingArguments:1183; Trainer |
| `save_total_limit` | 2 | 3 | 2 | TrainingArguments:1201; Trainer rotation |
| `save_only_model` | true | true | true | TrainingArguments:1171; Trainer saves no optimizer/scheduler/random states for resume |
| `logging_steps` | 1 | 1 | 1 | TrainingArguments:1001; Trainer |
| `logging_first_step` | true | true | true | TrainingArguments:1010; Trainer |
| `report_to` | wandb | wandb | none | TrainingArguments:1059; `halo/configs/parser.py:285` preserves CLI `none`; Trainer integrations |
| `dataloader_num_workers` | 4 | 4 | 2 | TrainingArguments:1323; Trainer data loader |
| `assistant_message_template` | `[/INST]` | `[/INST]` | `[/INST]` | `halo/configs/sft.py:44–52,75–79`; SFT:180–199; marker immediately before assistant text, ending at EOS |

No unsupported draft key found. Values such as batch 8, warmup 10, the 2,048 cap and cadence are run choices, not validated parameters copied from the eight-GPU measurements. With only 12 train rows the draft may never reach its periodic eval/save intervals and a 10-step warmup may span the run; confirm actual step count/cadence and memory before treating the draft as a measured schedule. The documented one-GPU smoke launch is `halo launch sft <yaml> -n 1`, not the draft comment's `torchrun --nproc_per_node=1`.

Relevant omitted keys: `model_revision` is TRL ModelConfig:85 (`main` by default); SFT probes with it and `halo/model_loading/parallel/loader.py:282–286,411–419,448–450` follows the resolved source for weights/tokenizer and records it. `trust_remote_code` defaults false (`halo/configs/script_arguments.py:105–113`); selected config has no `auto_map`. Training uses Halo's `bf16` default (unless FP16 opted in; `halo/configs/parser.py:20–22`, `halo/model_loading/dtype.py:52–57`), not TRL's `dtype` field; do not put `torch_dtype` in the YAML or precision overrides in `model_init_kwargs`. `lora_dropout` is a verified ModelConfig key, default 0.05 and passed by [TRL get_peft_config](https://github.com/huggingface/trl/blob/v1.14.2/trl/trainer/utils.py#L271-L295); neither recipe nor draft sets it. `max_steps` is TrainingArguments:779 and is set to 2 only by the smoke launcher. `train_on_completions_only` defaults true. `chat_template` and `force_chat_template` exist (`halo/configs/script_arguments.py:229–241`, `halo/model_loading/tokenizer_setup.py:104–136,319–321`); none is needed here. TRL's `chat_template_path` is explicitly refused by Halo's SFT entry point (`halo/entrypoints/data_setup.py:74–97`).

## Adapter, datasets and image differences

- Halo selects `AutoModelForImageTextToText` and loads the full `Mistral3ForConditionalGeneration` with Pixtral tower/projector, even for text (`halo/model_loading/model_preparation.py:95–119`; `halo/entrypoints/model_setup.py:413–475`). `text_only_model: true` is refused for the composite; text rows never reach the vision tower. The 14B/example and 8B/draft pattern `.*language_model\.layers\.\d+\.(self_attn\.(q_proj|k_proj|v_proj|o_proj)|mlp\.(gate_proj|up_proj|down_proj))` avoids the vision tower and projector. Bare projection names also match Pixtral, and `all-linear` reaches the projector too. Model notes:41 document 560 keys in the 14B adapter and none outside the language layers; the one-H100 8B checkpoint smoke is recorded separately.
- UltraChat [Hub card and schema](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k/tree/8049631c405ae6576f93f445c6b8166f76f5505a) declare MIT, strings `prompt` and `prompt_id`, and `messages: list[{role: string, content: string}]`. The examples' `HuggingFaceH4/ultrachat_200k@train_sft` uses `@split` (not a revision; `halo/data/sources/paths.py:80`); the example loader leaves dataset revision floating. The Qwen smoke pins the recorded UltraChat SHA through `load_dataset`, not a Halo YAML key.
- Pilot converter `competition/output_prediction/halo_sft/convert.py:27–43` produces the Halo row shape from canonical `splits/v0.1/{train,dev}.jsonl`. `build_hf_release.py:129–151` checks manifest/Parquet hashes, columns and ordered IDs, then persists train/dev as `DatasetDict(train,test)`; `halo/data/sources/loading.py:88–101,154–186` uses local `load_from_disk` and preserves a curated pair without `test_size`. The release loader dry-run `loader_dry_run.py:23–42` compares loaded rows with source and excludes final-eval/regression; existing evidence in `agent-docs/PROGRESS.md:26–28`. I ran the stdlib conversion and schema assertions on the frozen archive rows, not a new Halo/Hub load. Pinned template uses `strftime_now` for the default system message, renders `[/INST]` before the assistant, and uses tokenizer EOS `</s>`; explicit system messages and nonempty replies in all 18 staged source rows meet that contract.
- `scripts/profiling/modal_sft_smoke.py:19–55,105–123,139–166,182–200` injects the model pin, stages the dataset, shrinks to batch 1/accumulation 1, 1,024 tokens, two steps, no eval/no warmup, save at step 2, zero loader workers and per-run paths; it uploads only the input config/staging helpers, not this checkout's Halo. At `:166` it launches from the image's own `/workspace`. Exact supplied YAML and result: `competition/sft-smoke-runs.md:98–134,3–16`.
- Release delta: compared private files directly to tag `v1.3.0` (`14a6ce3199ce22005bd683e8f60c67391637b4bc`). Both examples, model notes, parser, SFT script/model argument definitions, dtype/loader, local dataset loader and Trainer classes are byte-identical. Private changes do add a CP-only LoRA target guard (`halo/model_loading/parallel/peft_setup.py:303`), checkpoint-config/image family validation (`scripts/training/sft.py:406–412`, `halo/entrypoints/data_setup.py:169–189`), and PP/media guards and a Muse model patch. They do not change behavior for the draft's dense, text-only data, unsharded single-GPU run; none of its keys has an observed applicable version-specific change. This is a source comparison plus existing bounded runtime evidence, not an equivalence test of the full schedule.
