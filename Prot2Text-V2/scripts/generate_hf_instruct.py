"""Generate Prot2Text-V2 predictions with the official Hugging Face model.

This script is intended for evaluation with the published full model:
xiao-fei/Prot2Text-V2-11B-Instruct-hf

It reads the same CSV format used by the repository's light dataloader and
writes JSON files compatible with scripts/benchmark.py.
"""

import argparse
from datetime import datetime
import json
import os
from typing import Dict, List

import pandas as pd
import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

import scripts.utils_argparse as utils_argparse


SYSTEM_MESSAGE = (
    "You are a scientific assistant specialized in protein function "
    "predictions. Given the sequence embeddings and other information "
    "of a protein, describe its function clearly and concisely in "
    "professional language. "
)
PLACEHOLDER_TOKEN = "<|reserved_special_token_1|>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", default="xiao-fei/Prot2Text-V2-11B-Instruct-hf")
    parser.add_argument("--esm_path", default="facebook/esm2_t36_3B_UR50D")
    parser.add_argument("--llama_path", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--root_csv_dir", default="./data")
    parser.add_argument("--generate_split", default="all")
    parser.add_argument("--save_generation_dir", default="./generations_pfud")
    parser.add_argument("--save_generation_postfix_identifier", default=None)
    parser.add_argument("--torch_dtype", type=utils_argparse.str2dtype, default=torch.bfloat16)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--max_sequence_length", type=int, default=1021)
    parser.add_argument("--max_generation_length", type=int, default=256)
    parser.add_argument("--num_beams", type=int, default=1)
    parser.add_argument("--do_sample", type=utils_argparse.str2bool, default=False)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=50)
    parser.add_argument("--include_text_fields", type=utils_argparse.str2bool, default=False)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int, default=None)
    return parser.parse_args()


def build_prompt(row: Dict[str, object], sequence_length: int, include_text_fields: bool) -> List[Dict[str, str]]:
    if include_text_fields:
        name = row.get("Full Name")
        taxon = row.get("taxon")
        name = name if isinstance(name, str) and name else "unknown"
        taxon = taxon if isinstance(taxon, str) and taxon else "unknown"
        user_message = (
            f"Protein name: {name}; Taxon: {taxon}; "
            + "Sequence embeddings: "
            + PLACEHOLDER_TOKEN * sequence_length
        )
    else:
        user_message = "Sequence embeddings: " + PLACEHOLDER_TOKEN * sequence_length

    return [
        {"role": "system", "content": SYSTEM_MESSAGE},
        {"role": "user", "content": user_message},
    ]


def main() -> None:
    args = parse_args()
    os.makedirs(args.save_generation_dir, exist_ok=True)

    csv_path = os.path.join(args.root_csv_dir, f"{args.generate_split}.csv")
    data = pd.read_csv(csv_path).to_dict(orient="records")
    if args.limit is not None:
        data = data[:args.limit]

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", str(rank)))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    data = data[rank::world_size]
    print(f"rank={rank} local_rank={local_rank} world_size={world_size} rows={len(data)}")

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        torch_dtype=args.torch_dtype,
    )
    if args.device == "cuda" and torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    model.eval()

    esm_tokenizer = AutoTokenizer.from_pretrained(args.esm_path)
    llama_tokenizer = AutoTokenizer.from_pretrained(
        args.llama_path,
        pad_token="<|reserved_special_token_0|>",
    )
    llama_tokenizer.padding_side = "left"
    esm_tokenizer.padding_side = "right"

    predictions: Dict[str, Dict[str, str]] = {}

    for start in tqdm(range(0, len(data), args.batch_size)):
        batch = data[start:start + args.batch_size]
        sequences = [
            str(row["sequence"])[:args.max_sequence_length]
            for row in batch
        ]
        tokenized_sequences = esm_tokenizer(
            sequences,
            truncation=True,
            padding="longest",
            max_length=args.max_sequence_length + 2,
            return_tensors="pt",
        )
        sequence_lengths = tokenized_sequences["attention_mask"].sum(dim=1).tolist()
        conversations = [
            build_prompt(row, sequence_length, args.include_text_fields)
            for row, sequence_length in zip(batch, sequence_lengths)
        ]
        tokenized_prompts = llama_tokenizer.apply_chat_template(
            conversations,
            add_generation_prompt=True,
            tokenize=True,
            padding="longest",
            return_tensors="pt",
            return_dict=True,
        )

        with torch.no_grad():
            generated = model.generate(
                inputs=tokenized_prompts["input_ids"].to(model.device),
                attention_mask=tokenized_prompts["attention_mask"].to(model.device),
                protein_input_ids=tokenized_sequences["input_ids"].to(model.device),
                protein_attention_mask=tokenized_sequences["attention_mask"].to(model.device),
                max_new_tokens=args.max_generation_length,
                eos_token_id=128009,
                pad_token_id=128002,
                return_dict_in_generate=False,
                num_beams=args.num_beams,
                do_sample=args.do_sample,
                temperature=args.temperature,
                top_p=args.top_p,
                top_k=args.top_k,
            )

        decoded = llama_tokenizer.batch_decode(generated.cpu(), skip_special_tokens=True)
        for row, prediction in zip(batch, decoded):
            predictions[str(row["AlphaFoldDB"])] = {
                "true": str(row["function"]),
                "pred": prediction,
            }

    timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
    identifier = args.save_generation_postfix_identifier or args.generate_split
    output_path = os.path.join(
        args.save_generation_dir,
        (
            f"generation_{timestamp}_[{identifier}]_rank{rank}.json"
            if world_size > 1
            else f"generation_{timestamp}_[{identifier}].json"
        ),
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        json.dump(predictions, handle, indent=4)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
