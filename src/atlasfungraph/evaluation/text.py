"""CLIP category and BERT predicate retrieval for the benchmark vocabularies."""

from functools import cached_property

import numpy as np


def unit_rows(values):
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Text embeddings must form a finite two-dimensional array")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if (norms == 0).any() or not np.isfinite(norms).all():
        raise ValueError("Text embeddings must have finite nonzero norms")
    return values / norms


class TextRetrieval:
    def __init__(
        self, kind, model, vocabulary, *, device, batch_size, local_files_only, frozen=None
    ):
        self.kind = kind
        self.model_name = model
        self.vocabulary = vocabulary
        self.device = device
        self.batch_size = batch_size
        self.local_files_only = local_files_only
        self.frozen = frozen

    @cached_property
    def encoder(self):
        import torch
        from transformers import AutoTokenizer, BertModel, CLIPModel

        options = {"local_files_only": self.local_files_only}
        tokenizer = AutoTokenizer.from_pretrained(self.model_name, **options)
        model_class = CLIPModel if self.kind == "clip" else BertModel
        model = model_class.from_pretrained(self.model_name, **options).to(self.device).eval()
        return torch, tokenizer, model

    def encode(self, terms):
        torch, tokenizer, model = self.encoder
        # The original BERT scorer averages every token position in a scene's text batch.
        # Tokenizing the entire collection first keeps the same padding across mini-batches.
        options = {"max_length": 512} if self.kind == "bert" else {}
        inputs = tokenizer(terms, padding=True, truncation=True, return_tensors="pt", **options)
        results = []
        with torch.inference_mode():
            for start in range(0, len(terms), self.batch_size):
                stop = start + self.batch_size
                batch = {key: value[start:stop].to(self.device) for key, value in inputs.items()}
                if self.kind == "clip":
                    features = model.get_text_features(**batch)
                    vectors = getattr(features, "pooler_output", features)
                else:
                    vectors = model(**batch).last_hidden_state.mean(dim=1)
                results.append(vectors.float().cpu().numpy())
        return unit_rows(np.concatenate(results))

    @cached_property
    def reference(self):
        if self.frozen is None:
            return self.encode(self.vocabulary)
        values = unit_rows(np.load(self.frozen, allow_pickle=False))
        if len(values) != len(self.vocabulary):
            raise ValueError(f"Vocabulary length does not match embeddings in {self.frozen}")
        return values

    def rank(self, queries, top_k):
        queries = sorted(set(queries))
        if not queries or not self.vocabulary:
            return dict.fromkeys(queries, ())
        vectors = self.encode(queries)
        if vectors.shape[1] != self.reference.shape[1]:
            raise ValueError(
                f"{self.kind.upper()} query and vocabulary embedding dimensions differ"
            )
        similarity = vectors @ self.reference.T
        order = np.argsort(-similarity, axis=1, kind="stable")[:, :top_k]
        return {
            text: tuple(self.vocabulary[idx] for idx in row) for text, row in zip(queries, order)
        }
