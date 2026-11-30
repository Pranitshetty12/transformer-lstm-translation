"""Post-LN Transformer: Vaswani et al., https://arxiv.org/abs/1706.03762.
Uses basic PyTorch operations, with custom attention and layer normalization.
"""
import math
from dataclasses import dataclass, asdict
import torch
from torch import nn
from torch.nn import functional as F

PAD, UNK, BOS, EOS = 0, 1, 2, 3

@dataclass
class Config:
    vocab_size: int
    dim: int = 64
    layers: int = 2
    heads: int = 4
    ff: int = 256
    dropout: float = 0.1
    max_length: int = 128
    lstm_hidden: int = 64

    def dictionary(self):
        return asdict(self)

class LayerNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        variance = (x - mean).square().mean(-1, keepdim=True)
        return (x - mean) * torch.rsqrt(variance + self.eps) * self.weight + self.bias

class PositionalEncoding(nn.Module):
    def __init__(self, dim, max_length):
        super().__init__()
        position = torch.arange(max_length, dtype=torch.float32)[:, None]
        frequency = torch.exp(torch.arange(0, dim, 2) * (-math.log(10000.0) / dim))
        table = torch.zeros(max_length, dim)
        table[:, 0::2] = torch.sin(position * frequency)
        table[:, 1::2] = torch.cos(position * frequency[:table[:, 1::2].shape[1]])
        self.register_buffer('table', table[None])

    def forward(self, x):
        if x.size(1) > self.table.size(1):
            raise ValueError('Sequence exceeds positional encoding length')
        return x + self.table[:, :x.size(1)]

class MultiHeadAttention(nn.Module):
    def __init__(self, dim, heads, dropout):
        super().__init__()
        if dim % heads:
            raise ValueError('dim must be divisible by heads')
        self.heads, self.depth = heads, dim // heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.output = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.capture = False
        self.weights = None

    def forward(self, query, key, value, allowed):
        def split(x, projection):
            return projection(x).reshape(x.size(0), x.size(1), self.heads, self.depth).transpose(1, 2)
        q, k, v = split(query, self.q), split(key, self.k), split(value, self.v)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.depth)
        weights = scores.masked_fill(~allowed, -torch.inf).softmax(-1)
        if self.capture:
            self.weights = weights.detach().cpu()
        context = self.dropout(weights) @ v
        context = context.transpose(1, 2).contiguous().reshape(query.size(0), query.size(1), -1)
        return self.output(context)

class EncoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.attention = MultiHeadAttention(c.dim, c.heads, c.dropout)
        self.ff = nn.Sequential(nn.Linear(c.dim, c.ff), nn.ReLU(), nn.Linear(c.ff, c.dim))
        self.norm1, self.norm2 = LayerNorm(c.dim), LayerNorm(c.dim)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, mask):
        x = self.norm1(x + self.drop(self.attention(x, x, x, mask)))
        return self.norm2(x + self.drop(self.ff(x)))

class DecoderLayer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.self_attention = MultiHeadAttention(c.dim, c.heads, c.dropout)
        self.cross_attention = MultiHeadAttention(c.dim, c.heads, c.dropout)
        self.ff = nn.Sequential(nn.Linear(c.dim, c.ff), nn.ReLU(), nn.Linear(c.ff, c.dim))
        self.norm1, self.norm2, self.norm3 = LayerNorm(c.dim), LayerNorm(c.dim), LayerNorm(c.dim)
        self.drop = nn.Dropout(c.dropout)

    def forward(self, x, memory, src_mask, tgt_mask):
        x = self.norm1(x + self.drop(self.self_attention(x, x, x, tgt_mask)))
        x = self.norm2(x + self.drop(self.cross_attention(x, memory, memory, src_mask)))
        return self.norm3(x + self.drop(self.ff(x)))

class Transformer(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        # Shared joint-BPE embeddings and output matrix, as in paper section 3.4.
        self.embedding = nn.Embedding(c.vocab_size, c.dim)
        self.position = PositionalEncoding(c.dim, c.max_length)
        self.dropout = nn.Dropout(c.dropout)
        self.encoder = nn.ModuleList([EncoderLayer(c) for _ in range(c.layers)])
        self.decoder = nn.ModuleList([DecoderLayer(c) for _ in range(c.layers)])
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def embed(self, tokens):
        return self.dropout(self.position(self.embedding(tokens) * math.sqrt(self.config.dim)))

    def encode(self, src):
        mask = src.ne(PAD)[:, None, None, :]
        x = self.embed(src)
        for layer in self.encoder:
            x = layer(x, mask)
        return x, mask

    def decode(self, dec, memory, src_mask):
        causal = torch.ones(dec.size(1), dec.size(1), dtype=torch.bool, device=dec.device).tril()
        mask = dec.ne(PAD)[:, None, None, :] & causal[None, None]
        x = self.embed(dec)
        for layer in self.decoder:
            x = layer(x, memory, src_mask, mask)
        return F.linear(x, self.embedding.weight)

    def forward(self, src, dec):
        return self.decode(dec, *self.encode(src))

class AttentiveLSTM(nn.Module):
    """Stacked LSTM seq2seq with Luong general attention, without input feeding."""
    def __init__(self, c):
        super().__init__()
        self.config = c
        h = c.lstm_hidden
        self.embedding = nn.Embedding(c.vocab_size, c.dim)
        self.drop = nn.Dropout(c.dropout)
        drop = c.dropout if c.layers > 1 else 0.0
        self.encoder = nn.LSTM(c.dim, h, c.layers, batch_first=True, dropout=drop)
        self.decoder = nn.LSTM(c.dim, h, c.layers, batch_first=True, dropout=drop)
        self.query = nn.Linear(h, h, bias=False)
        self.combine = nn.Linear(2*h, c.dim)

    def encode(self, src):
        lengths = src.ne(PAD).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(self.drop(self.embedding(src)), lengths, batch_first=True, enforce_sorted=False)
        memory, state = self.encoder(packed)
        memory, _ = nn.utils.rnn.pad_packed_sequence(memory, batch_first=True, total_length=src.size(1))
        return memory, state, src.ne(PAD)

    def decode(self, dec, memory, state, mask):
        output, _ = self.decoder(self.drop(self.embedding(dec)), state)
        score = self.query(output) @ memory.transpose(1, 2)
        weights = score.masked_fill(~mask[:, None], -torch.inf).softmax(-1)
        attended = torch.tanh(self.combine(torch.cat((output, weights @ memory), -1)))
        return F.linear(self.drop(attended), self.embedding.weight)

    def forward(self, src, dec):
        return self.decode(dec, *self.encode(src))

def build_model(kind, config):
    if kind not in ('transformer', 'lstm'):
        raise ValueError(kind)
    return Transformer(config) if kind == 'transformer' else AttentiveLSTM(config)

@torch.no_grad()
def greedy_decode(model, src, max_length):
    model.eval()
    context = model.encode(src)
    tokens = torch.full((src.size(0), 1), BOS, dtype=torch.long, device=src.device)
    finished = torch.zeros(src.size(0), dtype=torch.bool, device=src.device)
    for _ in range(max_length - 1):
        logits = model.decode(tokens, *context)[:, -1].clone()
        logits[:, [PAD, BOS]] = -torch.inf
        next_token = torch.where(finished, EOS, logits.argmax(-1))
        tokens = torch.cat((tokens, next_token[:, None]), 1)
        finished |= next_token.eq(EOS)
        if finished.all():
            break
    return tokens
