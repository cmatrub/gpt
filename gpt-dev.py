import marimo

__generated_with = "0.18.3"
app = marimo.App()


@app.cell
def _():
    import subprocess

    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

    subprocess.run(["wget", url])
    return


@app.cell
def _():
    with open("input.txt") as f:
        text = f.read()
    return (text,)


@app.cell
def _(text):
    print(f"length of text: {len(text)}")
    print(text[:1000])
    return


@app.cell
def _(text):
    # Build the vocabulary
    chars = sorted(list(set(text)))
    vocab_size = len(chars)
    print(''.join(chars))
    print(vocab_size)
    return chars, vocab_size


@app.cell
def _(chars):
    stoi = {c:i for i, c in enumerate(chars)}
    itos = {i:c for i, c in enumerate(chars)}
    def encode(s: str) -> list:
         return [stoi[c] for c in s]

    def decode(l: list) -> str:
         return ''.join([itos[i] for i in l])

    print(encode("hi! there"))
    print(decode(encode("hii there")))
    return decode, encode


@app.cell
def _(encode, text):
    import torch

    data = torch.tensor(encode(text), dtype=torch.long)

    print(data.shape, data.dtype)
    return data, torch


@app.cell
def _(data):
    print("first thousand characters of tokenized version", data[:1000])
    return


@app.cell
def _(data):
    # train/validation split 90%
    n = int(0.9*len(data))

    train_data, val_data = data[:n], data[n:]
    return train_data, val_data


@app.cell
def _(torch, train_data, val_data):
    torch.manual_seed(1337)
    batch_size = 32 # context length
    block_size = 8

    def get_batch(split):
        data = train_data if split == "train" else val_data
        ix = torch.randint(len(data)-block_size, (batch_size,))
        x = torch.stack([data[i:i+block_size] for i in ix])
        y = torch.stack([data[i+1:i+block_size+1] for i in ix])
        return x, y

    """ xb, yb = get_batch('train')
    print('inputs:')
    print(xb.shape)
    print(xb)
    print('targets:')
    print(yb.shape)
    print(yb)

    print('-----')

    for b in range(batch_size):
        for t in range(block_size):
            context = xb[b, :t+1]
            target = yb[b, t]
            print(f"when context is {context.tolist()} target is {target}") """
    return (get_batch,)


@app.cell
def _(xb):
    print(xb)
    return


@app.cell
def _(torch, vocab_size):
    #import torch
    import torch.nn as nn
    from torch.nn import functional as F
    torch.manual_seed(1337)

    class BigramLanguageModel(nn.Module):
        def __init__(self, vocab_size):
            super().__init__()
            self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

        def forward(self, idx, targets=None):
            logits = self.token_embedding_table(idx) # (B,T,C)

            if targets is None:
             loss = None
            else:
             B, T, C = logits.shape
             logits = logits.view(B*T, -1)
             targets = targets.view(B*T)
             loss = F.cross_entropy(logits, targets)

            return logits, loss

        def generate(self, idx, max_new_tokens):
           for _ in range(max_new_tokens):
              logits, loss = self(idx)
              logits = logits[:, -1, :] # becomes (B, C)
              probs = F.softmax(logits, dim=-1)
              idx_next = torch.multinomial(probs, num_samples=1) # (B,1)
              idx = torch.cat((idx, idx_next), dim=1)

           return idx

    m = BigramLanguageModel(vocab_size)
    """
    logits, loss = m(xb, yb)
    print(logits.shape)
    print(loss) """

    # print(decode(m.generate(idx=torch.zeros((1,1), dtype=torch.long), max_new_tokens=100)[0].tolist()))

    return (m,)


@app.cell
def _(m, torch):
    optimizer = torch.optim.Adam(m.parameters(), lr=1e-3)
    return (optimizer,)


@app.cell
def _(get_batch, m, optimizer):
    for steps in range(10000):

        xb, yb = get_batch('train')

        logits, loss = m(xb, yb)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if steps % 100 == 0:
            print(steps, loss.item())


    return (xb,)


@app.cell
def _(decode, m, torch):
    print(decode(m.generate(idx=torch.zeros((1,1), dtype=torch.long), max_new_tokens=100)[0].tolist()))
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
