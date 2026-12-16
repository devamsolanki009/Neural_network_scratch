"""
Character-level Bigram Language Model
====================================

A single-file version of the gpt_dev.ipynb notebook.

Place input.txt in the same directory as this script, then run:
    python gpt_dev.py

This is still the BigramLanguageModel from the notebook, not the
self-attention Transformer introduced in later sections of the tutorial.
"""

from pathlib import Path

import torch
import torch.nn as nn
from torch.nn import functional as F


# ---------------------------------------------------------------------
# 1. Configuration
# ---------------------------------------------------------------------

torch.manual_seed(1337)

# Automatically use an NVIDIA GPU when CUDA is available.
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

batch_size = 32
block_size = 8
max_iters = 10_000
eval_interval = 500
eval_iters = 200
learning_rate = 1e-3
max_new_tokens = 500


# ---------------------------------------------------------------------
# 2. Read and prepare the text
# ---------------------------------------------------------------------

# Keep input.txt in the same folder as this .py file.
input_path = Path(__file__).resolve().parent / "input.txt"

if not input_path.exists():
    raise FileNotFoundError(
        f"Could not find {input_path}.\n"
        "Place input.txt in the same directory as this Python script."
    )

with input_path.open("r", encoding="utf-8") as file:
    input_text = file.read()

if len(input_text) == 0:
    raise ValueError("input.txt is empty. Add some training text and run again.")

print(f"Dataset characters: {len(input_text):,}")
print("First 500 characters:")
print(input_text[:500])


# ---------------------------------------------------------------------
# 3. Character-level tokenizer
# ---------------------------------------------------------------------

chars = sorted(set(input_text))
vocab_size = len(chars)

# String-to-integer and integer-to-string mappings.
stoi = {ch: i for i, ch in enumerate(chars)}
itos = {i: ch for i, ch in enumerate(chars)}

def encode(text):
    """Convert a string into a list of integer token IDs."""
    return [stoi[ch] for ch in text]

def decode(token_ids):
    """Convert a list of integer token IDs back into a string."""
    return "".join(itos[int(i)] for i in token_ids)


print(f"Vocabulary size: {vocab_size}")
print("Vocabulary:", "".join(chars))


# ---------------------------------------------------------------------
# 4. Convert data to tensors and create train/validation splits
# ---------------------------------------------------------------------

data = torch.tensor(encode(input_text), dtype=torch.long)

# First 90% for training; final 10% for validation.
split_index = int(0.9 * len(data))
train_data = data[:split_index].to(device)
val_data = data[split_index:].to(device)

if len(train_data) <= block_size or len(val_data) <= block_size:
    raise ValueError(
        f"Not enough data for block_size={block_size}. "
        "Both training and validation data must contain more than "
        "block_size tokens. Use a smaller block_size or a larger input.txt."
    )


# ---------------------------------------------------------------------
# 5. Batch generation
# ---------------------------------------------------------------------

def get_batch(split):
    """
    Return a batch of inputs x and next-token targets y.

    Shapes:
        x: (batch_size, block_size)
        y: (batch_size, block_size)

    The data, random indices, and returned batches are placed on `device`,
    so CUDA is used automatically when available.
    """
    source = train_data if split == "train" else val_data

    # Random starting positions, generated directly on the selected device.
    ix = torch.randint(
        low=0,
        high=len(source) - block_size,
        size=(batch_size,),
        device=device,
    )

    # Build all token positions for each randomly selected sequence.
    offsets = torch.arange(block_size, device=device)
    positions = ix.unsqueeze(1) + offsets.unsqueeze(0)

    # x contains the input sequence.
    # y contains the same sequence shifted one token to the right.
    x = source[positions]
    y = source[positions + 1]

    return x, y


# ---------------------------------------------------------------------
# 6. Bigram Language Model
# ---------------------------------------------------------------------

class BigramLanguageModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()

        # Each token ID directly looks up a vector of vocabulary-size logits.
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        # idx shape: (B, T)
        # logits shape: (B, T, vocab_size)
        logits = self.token_embedding_table(idx)

        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape

            # Cross-entropy expects:
            # logits:  (number_of_predictions, number_of_classes)
            # targets: (number_of_predictions,)
            logits = logits.view(B * T, C)
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens):
        """
        Generate tokens autoregressively, one token at a time.

        idx is a (B, T) tensor containing the starting token(s).
        """
        for _ in range(max_new_tokens):
            logits, _ = self(idx)

            # Select the predictions for the last time step.
            logits = logits[:, -1, :]  # (B, vocab_size)

            # Convert logits to probabilities.
            probs = F.softmax(logits, dim=-1)

            # Sample one next token for each sequence in the batch.
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # Append the sampled token to the sequence.
            idx = torch.cat((idx, idx_next), dim=1)

        return idx


# ---------------------------------------------------------------------
# 7. Estimate train and validation loss
# ---------------------------------------------------------------------

@torch.no_grad()
def estimate_loss(model):
    """Average the loss over several batches for train and validation."""
    model.eval()
    results = {}
    
    for split in ("train", "val"):
        losses = torch.zeros(eval_iters)

        for k in range(eval_iters):
            xb, yb = get_batch(split)
            _, loss = model(xb, yb)
            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()
    return results


# ---------------------------------------------------------------------
# 8. Create model and optimizer
# ---------------------------------------------------------------------

model = BigramLanguageModel(vocab_size).to(device)

# All model parameters are now on the selected device.
optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)


# ---------------------------------------------------------------------
# 9. Training loop
# ---------------------------------------------------------------------

print("\nStarting training...")

for step in range(max_iters):

    # Evaluate periodically on both training and validation data.
    if step % eval_interval == 0 or step == max_iters - 1:
        losses = estimate_loss(model)
        print(
            f"step {step:5d}: "
            f"train loss {losses['train']:.4f}, "
            f"val loss {losses['val']:.4f}"
        )

    # Sample a training batch.
    xb, yb = get_batch("train")

    # Forward pass and loss calculation.
    _, loss = model(xb, yb)

    # Backpropagation and parameter update.
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()


# ---------------------------------------------------------------------
# 10. Generate text from the trained model
# ---------------------------------------------------------------------

print("\nTraining complete. Generating text...")

# Start generation with token ID 0, matching the notebook.
start_context = torch.zeros((1, 1), dtype=torch.long, device=device)

generated_tokens = model.generate(
    idx=start_context,
    max_new_tokens=max_new_tokens,
)[0].tolist()

generated_text = decode(generated_tokens)

print("\n" + "=" * 70)
print("GENERATED TEXT")
print("=" * 70)
print(generated_text)
print("=" * 70)
