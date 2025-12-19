# -*- coding: utf-8 -*-
from typing import List
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

class BertMeanPoolEncoder:
    def __init__(self, model_name: str, max_length: int = 256, device: str | None = None):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        self.model = AutoModel.from_pretrained(model_name)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.model.to(self.device)
        self.model.eval()
        self.max_length = max_length

        # 让 GPU 更快（对推理很有用）
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            try:
                torch.set_float32_matmul_precision("high")
            except Exception:
                pass

            # AMP dtype：优先 bf16（更稳），不支持再 fp16
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            self.amp_dtype = None

    @torch.inference_mode()
    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        all_vecs = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i+batch_size]
            enc = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            enc = {k: v.to(self.device) for k, v in enc.items()}

            if self.device.startswith("cuda"):
                with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                    out = self.model(**enc)
                    last_hidden = out.last_hidden_state
            else:
                out = self.model(**enc)
                last_hidden = out.last_hidden_state

            mask = enc["attention_mask"].unsqueeze(-1).float()
            summed = (last_hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1e-6)
            mean_pooled = summed / counts

            all_vecs.append(mean_pooled.detach().cpu().to(torch.float32).numpy())

        return np.vstack(all_vecs).astype(np.float32)
