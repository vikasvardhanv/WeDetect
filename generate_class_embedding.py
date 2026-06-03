# generate_class_embedding.py
from collections import OrderedDict
from typing import List, Sequence, Tuple
import argparse
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

try:
    from transformers import AutoTokenizer, AutoConfig, XLMRobertaModel
except ImportError:
    AutoTokenizer = None
    AutoConfig = None
    # Bug fix: the optional import previously bound a non-existent name
    # (`HFBertModel`) instead of the actually-imported `XLMRobertaModel`.
    # If transformers is missing, referencing XLMRobertaModel elsewhere would
    # raise NameError instead of a clear failure, so we set it to None here.
    XLMRobertaModel = None


class XLMRobertaLanguageBackbone(nn.Module):

    def __init__(
        self,
        ckpt_path,
        frozen_modules: Sequence[str] = (),
    ) -> None:
        super().__init__()
        if XLMRobertaModel is None:
            raise ImportError(
                'transformers is required to use XLMRobertaLanguageBackbone. '
                'Please install it via `pip install transformers`.')
        self.tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
        self.model = XLMRobertaModel.from_pretrained(ckpt_path)
        self.frozen_modules = frozen_modules
        self._freeze_modules()

    def _freeze_modules(self) -> None:
        for name, module in self.model.named_modules():
            for frozen_name in self.frozen_modules:
                if name.startswith(frozen_name):
                    module.eval()
                    for param in module.parameters():
                        param.requires_grad = False
                    break

    def forward(self, texts: Sequence[str]) -> torch.Tensor:
        device = next(self.model.parameters()).device
        tokenized = self.tokenizer(
            list(texts),
            padding=True,
            truncation=True,
            return_tensors='pt',
        )
        tokenized = {k: v.to(device) for k, v in tokenized.items()}
        outputs = self.model(**tokenized)
        # Use mean pooling over the token embeddings, masked by attention.
        last_hidden = outputs.last_hidden_state
        mask = tokenized['attention_mask'].unsqueeze(-1).type_as(last_hidden)
        summed = (last_hidden * mask).sum(dim=1)
        counts = mask.sum(dim=1).clamp(min=1e-9)
        embeddings = summed / counts
        embeddings = F.normalize(embeddings, p=2, dim=-1)
        return embeddings
