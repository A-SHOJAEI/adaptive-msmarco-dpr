from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, List

import torch
from torch import nn
from transformers import AutoModel, AutoTokenizer


@dataclass
class EncoderBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


class HashTokenizer:
    def __init__(self, vocab_size: int, max_length: int) -> None:
        self.vocab_size = max(vocab_size, 1024)
        self.max_length = max_length

    def _token_to_id(self, token: str) -> int:
        digest = hashlib.sha1(token.encode("utf-8")).digest()
        value = int.from_bytes(digest[:4], "little")
        return value % self.vocab_size

    def encode_batch(self, texts: List[str], device: torch.device) -> EncoderBatch:
        input_ids = torch.zeros((len(texts), self.max_length), dtype=torch.long)
        attention_mask = torch.zeros((len(texts), self.max_length), dtype=torch.long)

        for row, text in enumerate(texts):
            tokens = text.lower().split()
            token_ids = [self._token_to_id(tok) for tok in tokens[: self.max_length]]
            if not token_ids:
                token_ids = [0]
            length = len(token_ids)
            input_ids[row, :length] = torch.tensor(token_ids, dtype=torch.long)
            attention_mask[row, :length] = 1

        return EncoderBatch(input_ids=input_ids.to(device), attention_mask=attention_mask.to(device))


class HashTextEncoder(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int, dropout: float) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.proj = nn.Linear(embedding_dim, embedding_dim)
        self.norm = nn.LayerNorm(embedding_dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, batch: EncoderBatch) -> torch.Tensor:
        x = self.embedding(batch.input_ids)
        mask = batch.attention_mask.unsqueeze(-1)
        x = x * mask
        lengths = torch.clamp(mask.sum(dim=1), min=1)
        pooled = x.sum(dim=1) / lengths
        pooled = self.proj(self.dropout(pooled))
        pooled = self.norm(pooled)
        return torch.nn.functional.normalize(pooled, dim=-1)


class HFTextEncoder(nn.Module):
    def __init__(self, model_name: str, max_length: int) -> None:
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        self.max_length = max_length

    def encode_batch(self, texts: List[str], device: torch.device) -> EncoderBatch:
        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        return EncoderBatch(
            input_ids=encoded["input_ids"].to(device),
            attention_mask=encoded["attention_mask"].to(device),
        )

    def forward(self, batch: EncoderBatch) -> torch.Tensor:
        outputs = self.model(input_ids=batch.input_ids, attention_mask=batch.attention_mask)
        hidden = outputs.last_hidden_state
        mask = batch.attention_mask.unsqueeze(-1)
        hidden = hidden * mask
        lengths = torch.clamp(mask.sum(dim=1), min=1)
        pooled = hidden.sum(dim=1) / lengths
        return torch.nn.functional.normalize(pooled, dim=-1)


class BiEncoder(nn.Module):
    def __init__(self, model_config: Dict) -> None:
        super().__init__()
        encoder_type = model_config.get("encoder_type", "hash")
        max_length = int(model_config.get("max_length", 256))

        self.encoder_type = encoder_type
        if encoder_type == "hash":
            vocab_size = int(model_config.get("vocab_size", 50000))
            emb_dim = int(model_config.get("embedding_dim", 256))
            dropout = float(model_config.get("dropout", 0.1))
            self.tokenizer = HashTokenizer(vocab_size=vocab_size, max_length=max_length)
            self.encoder = HashTextEncoder(vocab_size=vocab_size, embedding_dim=emb_dim, dropout=dropout)
        elif encoder_type == "hf":
            model_name = str(model_config.get("hf_model_name"))
            self.encoder = HFTextEncoder(model_name=model_name, max_length=max_length)
            self.tokenizer = None
        else:
            raise ValueError(f"Unsupported model.encoder_type: {encoder_type}")

    def encode_texts(self, texts: List[str], device: torch.device) -> torch.Tensor:
        if self.encoder_type == "hash":
            batch = self.tokenizer.encode_batch(texts, device=device)
            return self.encoder(batch)

        batch = self.encoder.encode_batch(texts, device=device)
        return self.encoder(batch)
