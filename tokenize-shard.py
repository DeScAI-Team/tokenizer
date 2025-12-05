import argparse
import os
from datasets import load_dataset
from transformers import AutoTokenizer

def tokenize_jsonl_shard(input_jsonl_path, output_dir):
    """Tokenizes a single JSONL shard and saves the output.

    Args:
        input_jsonl_path (str): Path to the input JSONL file.
        output_dir (str): Directory to save the tokenized dataset shard.
    """
    print(f"Loading JSONL file from '{input_jsonl_path}'...")
    dataset_shard = load_dataset('json', data_files=input_jsonl_path, split='train')
    print(f"JSONL file loaded. Number of examples: {len(dataset_shard)}")

    print("Initializing tokenizer...")
    # The tokenizer will be loaded for each shard. For efficiency in a real cluster,
    # you might load it once per node outside this function if possible.
    tokenizer = AutoTokenizer.from_pretrained('mistralai/Mixtral-8x22B-Instruct-v0.1')
    print("Tokenizer initialized.")

    def tokenize_function(examples):
        return tokenizer(examples['text'], truncation=True, max_length=8192)

    print("Tokenizing dataset shard...")
    tokenized_shard = dataset_shard.map(tokenize_function, batched=True)
    print("Tokenization complete. Removing 'text' column...")

    if 'text' in tokenized_shard.features:
        tokenized_shard = tokenized_shard.remove_columns(['text'])
    print("Original 'text' column removed.")

    os.makedirs(output_dir, exist_ok=True)
    print(f"Saving tokenized dataset to '{output_dir}'...")
    tokenized_shard.save_to_disk(output_dir)
    print(f"Tokenized dataset shard saved successfully to '{output_dir}'.")
    print(f"Saved dataset info: {tokenized_shard}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tokenize a JSONL dataset shard.')
    parser.add_argument('--input_path', type=str, required=True,
                        help='Path to the input JSONL file.')
    parser.add_argument('--output_dir', type=str, required=True,
                        help='Directory to save the tokenized dataset shard.')

    args = parser.parse_args()

    tokenize_jsonl_shard(args.input_path, args.output_dir)
