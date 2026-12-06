"""Tab 4, step 5: cross-encoder reranking of the fused candidate list.

The original implementation had no reranker (the spec calls for one: "Rerank. Cross-encoder over the
top 50 to 100"). A small MS-MARCO MiniLM cross-encoder scores (query, chunk) pairs jointly; it is the most
expensive query-time step, so it only sees the top-N fused candidates.

Performance finding (docs/05, issue #P1): the stock fp32 ONNX model with 512-token padding cost ~2.1 s for
40 pairs on a 4-vCPU box -- unusable for interactive search. The int8-quantised model with the pair length
capped at 192 word-pieces runs the same 40 pairs in ~0.27 s (7.6x faster) with Spearman 0.96 against the
fp32 ordering, so it is the default. `RERANK_FP32=1` restores the full-precision model.
"""
from __future__ import annotations

import math
import os
import threading

import numpy as np

_lock = threading.Lock()
_cache: dict[tuple, object] = {}

MAX_LEN = int(os.environ.get("RERANK_MAX_LEN", 192))


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


class CrossEncoderReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2", max_len: int = MAX_LEN):
        self.model_name, self.max_len = model_name, max_len
        self._session = None
        self._tok = None
        self._input_names: list[str] = []
        self.pairs_scored = 0

    def _ensure(self) -> None:
        if self._session is not None:
            return
        with _lock:
            if self._session is not None:
                return
            import onnxruntime as ort
            from huggingface_hub import hf_hub_download
            from tokenizers import Tokenizer

            quant = os.environ.get("RERANK_FP32") != "1"
            weights = hf_hub_download(self.model_name, "onnx/model_quantized.onnx" if quant else "onnx/model.onnx")
            tok = Tokenizer.from_file(hf_hub_download(self.model_name, "tokenizer.json"))
            tok.enable_truncation(max_length=self.max_len)
            tok.enable_padding()
            so = ort.SessionOptions()
            so.intra_op_num_threads = max(1, (os.cpu_count() or 2))
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._session = ort.InferenceSession(weights, so, providers=["CPUExecutionProvider"])
            self._input_names = [i.name for i in self._session.get_inputs()]
            self._tok = tok

    def score(self, query: str, passages: list[str], batch_size: int = 20) -> list[float]:
        """Relevance in [0, 1] (sigmoid of the cross-encoder logit) -- an *absolute* score, comparable across queries."""
        if not passages:
            return []
        self._ensure()
        out: list[float] = []
        for i in range(0, len(passages), batch_size):
            enc = self._tok.encode_batch([(query, p[:2000]) for p in passages[i:i + batch_size]])
            feed = {"input_ids": np.array([e.ids for e in enc], dtype=np.int64),
                    "attention_mask": np.array([e.attention_mask for e in enc], dtype=np.int64)}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.array([e.type_ids for e in enc], dtype=np.int64)
            logits = self._session.run(None, feed)[0].reshape(-1)
            out.extend(_sigmoid(logits).tolist())
        self.pairs_scored += len(passages)
        return out
