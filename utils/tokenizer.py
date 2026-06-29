import os

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

from datasets import load_dataset

from transformers import PreTrainedTokenizerFast 

TOKENIZER_PATH = "tokenizer_tinystories.json"

def build_tokenizer():
    
    if os.path.exists(TOKENIZER_PATH):

        tokenizer = Tokenizer.from_file(TOKENIZER_PATH)

        fast_tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            pad_token="[PAD]",
            unk_token="[UNK]",
            eos_token="[SEP]",
            cls_token="[CLS]",
            mask_token="[MASK]",
            model_max_length=512,
        )

        print(f"Loaded existing tokenizer from {TOKENIZER_PATH}")

        return fast_tokenizer

    print("Tokenizer not found, training new tokenizer...")
    
    # Load TinyStories Dataset
    dataset = load_dataset("roneneldan/TinyStories", split="train")

    texts = dataset["text"][:100000]

    # Initialize BPE Tokenizer
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = Whitespace()

    trainer = BpeTrainer(
        vocab_size=8192,
        special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"],
        min_frequency=2,
    )

    # Train
    tokenizer.train_from_iterator(texts, trainer)

    # Save to File
    tokenizer.save(TOKENIZER_PATH)
    print(f"Tokenizer trained and saved to {TOKENIZER_PATH}")

    fast_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token="[PAD]",
        unk_token="[UNK]",
        eos_token="[SEP]",
        cls_token="[CLS]",
        mask_token="[MASK]",
        model_max_length=512,
    )

    return fast_tokenizer