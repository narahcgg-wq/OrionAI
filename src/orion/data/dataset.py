import torch
from torch.utils.data import Dataset
import json
from pathlib import Path
from typing import List

class PretrainingDataset(Dataset):
    def __init__(self, data_path: str, tokenizer, max_seq_len: int = 512, split: str = 'train', val_ratio: float = 0.1, seed: int = 42):
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.split = split
        self.val_ratio = val_ratio
        self.seed = seed
        self.samples = self._load_and_pack()

    def _load_and_pack(self) -> List[torch.Tensor]:
        documents = []
        if not self.data_path.exists():
            return []
        with open(self.data_path, 'r', encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    if 'text' in data:
                        documents.append(data['text'])
                except json.JSONDecodeError:
                    continue
        generator = torch.Generator().manual_seed(self.seed)
        indices = torch.randperm(len(documents), generator=generator).tolist()
        val_size = int(len(documents)  self.val_ratio)
        train_indices = indices[val_size:]
        val_indices = indices[:val_size]
        selected_indices = train_indices if self.split == 'train' else val_indices
        selected_docs = [documents[i] for i in selected_indices]
        return self._pack_documents(selected_docs)

    def _pack_documents(self, documents: List[str]) -> List[torch.Tensor]:
        all_token_ids = []
        for doc in documents:
            ids = self.tokenizer.encode(doc, add_bos=True, add_eos=True)
            all_token_ids.extend(ids)
        packed_samples = []
        for i in range(0, len(all_token_ids), self.max_seq_len):
            chunk = all_token_ids[i:i + self.max_seq_len]
            if len(chunk) < self.max_seq_len:
                continue
            packed_samples.append(torch.tensor(chunk, dtype=torch.long))
        return packed_samples

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]
