from datasets import load_dataset

import torch

from torch.utils.data import Dataset, DataLoader

class TinyStoriesDataset(Dataset):

    def __init__(
        self,
        tokenizer,
        split="train",
        max_length=512
    ):
        # Save Parameters
        self.tokenizer = tokenizer
        self.max_length = max_length

        # Load Dataset
        dataset = load_dataset(
            "roneneldan/TinyStories",
            split=split
        )

        # Cache Texts
        self.texts = dataset["text"]
    
    # Get Length
    def __len__(self):
        return len(self.texts) 

    # Get Sample
    def __getitem__(self, idx):

        text = self.texts[idx]

        encoded = self.tokenizer.encode(
            text,
            truncation=True,
            max_length=self.max_length + 1
        )
        tokens = encoded.ids if hasattr(encoded, 'ids') else encoded

        # Padding
        if len(tokens) < self.max_length + 1:

            pad_len = (
                self.max_length + 1
                - len(tokens)
            )

            tokens += (
                [self.tokenizer.eos_token_id]
                * pad_len
            )
        
        # Tensor
        tokens = torch.tensor(
            tokens,
            dtype=torch.long
        )

        # Next Token Prediction

        # Input
        x = tokens[:-1]

        # Output
        y = tokens[1:]

        # shape: (512,)

        return x, y

def build_dataloader(
    tokenizer,
    batch_size,
    split="train"
):
    # Build Dataset
    dataset = TinyStoriesDataset(
        tokenizer,
        split=split
    )

    # Return DataLoader
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        pin_memory=True
    )
