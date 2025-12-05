import argparse
import os
from datasets import load_from_disk, concatenate_datasets, Dataset

def validate_tokenized_shards(shard_directories):
    """Loads and validates a list of tokenized dataset shards.

    Args:
        shard_directories (list): A list of paths to directories containing tokenized dataset shards.
    """
    loaded_shards = []
    print("--- Starting Validation of Tokenized Shards ---")

    if not shard_directories:
        print("No shard directories provided for validation.")
        return

    for i, shard_dir in enumerate(shard_directories):
        print(f"\nValidating shard {i+1}/{len(shard_directories)} from '{shard_dir}'...")
        if not os.path.exists(shard_dir):
            print(f"Error: Directory '{shard_dir}' does not exist.")
            continue

        try:
            shard = load_from_disk(shard_dir)
            print(f"Shard loaded successfully. Info: {shard}")

            # Basic structural validation
            if isinstance(shard, Dataset):
                if 'input_ids' in shard.features and 'attention_mask' in shard.features:
                    print("  ✅ Contains 'input_ids' and 'attention_mask' features.")
                    if len(shard) > 0:
                        print(f"  ✅ Contains {len(shard)} entries.")
                        # Optionally check a sample entry's length or type
                        # first_entry = shard[0]
                        # if isinstance(first_entry['input_ids'], list) and len(first_entry['input_ids']) > 0:
                        #     print("  ✅ First entry's 'input_ids' is a non-empty list.")
                        loaded_shards.append(shard)
                    else:
                        print("  ❌ Warning: Shard is empty.")
                else:
                    print("  ❌ Missing 'input_ids' or 'attention_mask' features.")
            else:
                print("  ❌ Loaded object is not a datasets.Dataset.")
        except Exception as e:
            print(f"  ❌ Failed to load or validate shard from '{shard_dir}': {e}")

    if loaded_shards:
        print("\n--- Concatenating Valid Shards ---")
        try:
            combined_dataset = concatenate_datasets(loaded_shards)
            print("Concatenated dataset created successfully.")
            print(combined_dataset)
            print(f"Total entries in combined dataset: {len(combined_dataset)}")
            print("First entry of the combined dataset:")
            print(combined_dataset[0])
            print("\n--- Validation Complete: Success ---")
        except Exception as e:
            print(f"Error during concatenation: {e}")
            print("\n--- Validation Complete: With Errors ---")
    else:
        print("\nNo valid shards were loaded. Cannot concatenate.")
        print("\n--- Validation Complete: No Valid Shards Found ---")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Validate tokenized dataset shards.')
    parser.add_argument('--shard_dirs', type=str, nargs='+', required=True,
                        help='List of directories where tokenized dataset shards are saved.')

    args = parser.parse_args()

    validate_tokenized_shards(args.shard_dirs)