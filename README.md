# Baselines Data

This repository stores filtered data files used for baseline evaluation.

## Prot2Text-V2 PFUD subset

Path: `Prot2Text-V2/data/`

- `all.csv`: merged PFUD `valid` + `test` rows that are present in the original Prot2Text data.
- `eval.csv`: PFUD `valid` rows matched in the original Prot2Text data.
- `test.csv`: PFUD `test` rows matched in the original Prot2Text data.
- `pfud_all.csv`: same matched rows as `all.csv`, with an extra `pfud_split` column.

The original PFUD accession field was normalized from values such as
`afdb_accesion_Q9YH05` to `Q9YH05` before matching against Prot2Text
`AlphaFoldDB`.

## Run Prot2Text-V2 Evaluation

From the repository root on the server:

```bash
cd Prot2Text-V2
```

Download the published model weights and tokenizers if the server can access
Hugging Face:

```bash
mkdir -p ../hf_models
huggingface-cli download xiao-fei/Prot2Text-V2-11B-Instruct-hf \
  --local-dir ../hf_models/Prot2Text-V2-11B-Instruct-hf
huggingface-cli download facebook/esm2_t36_3B_UR50D \
  --local-dir ../hf_models/esm2_t36_3B_UR50D
huggingface-cli download meta-llama/Llama-3.1-8B-Instruct \
  --local-dir ../hf_models/Llama-3.1-8B-Instruct
```

`meta-llama/Llama-3.1-8B-Instruct` requires Hugging Face access approval and a
logged-in token.

Generate predictions for the merged PFUD subset with the official full model:

```bash
python -m scripts.generate_hf_instruct \
  --model_path ../hf_models/Prot2Text-V2-11B-Instruct-hf \
  --esm_path ../hf_models/esm2_t36_3B_UR50D \
  --llama_path ../hf_models/Llama-3.1-8B-Instruct \
  --root_csv_dir ./data \
  --save_generation_dir ./generations_pfud \
  --save_generation_postfix_identifier pfud_all \
  --torch_dtype bfloat16 \
  --batch_size 1 \
  --generate_split all \
  --max_generation_length 256 \
  --num_beams 1 \
  --do_sample false
```

Compute metrics:

```bash
python -m scripts.benchmark \
  --read_generation_dir ./generations_pfud \
  --read_file_identifier pfud_all \
  --evaluate_exact_match true \
  --evaluate_bleu true \
  --evaluate_rouge true \
  --evaluate_bert_score false \
  --verbose true
```

## ProLLaMA PFUD LoRA Training

Path: `ProLLaMA/`

The added scripts support downstream LoRA instruction tuning on
`PFUD_no_structure.json` using `GreatCaptainNemo/ProLLaMA_Stage_1` as the base
model.

Prepare the dataset:

```bash
cd ProLLaMA/scripts
python prepare_pfud_no_structure.py \
  --input /path/to/PFUD_no_structure.json \
  --output-dir ./instruction_tuning_dataset_pfud \
  --eval-size 5000
```

Run a two-GPU LoRA training job:

```bash
PRETRAINED_MODEL=/path/to/ProLLaMA_Stage_1 \
DATASET_DIR=./instruction_tuning_dataset_pfud/train \
OUTPUT_DIR=./outputs/pfud_lora \
bash run_it_pfud.sh
```
