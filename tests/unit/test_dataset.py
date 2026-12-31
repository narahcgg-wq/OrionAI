import pytest
import torch
import json
from pathlib import Path
from src.orion.data.dataset import PretrainingDataset
from src.orion.tokenizer.core import OrionTokenizer

@pytest.fixture
def mock_corpus_file(tmp_path):
    corpus_file = tmp_path / "corpus.jsonl"
    data = [
        {"text": "Hello world this is a test document for pretraining dataset packing."},
        {"text": "Another short document."},
        {"text": "Deep learning models require careful data preparation and robust validation pipelines."}
    ]
    with open(corpus_file, 'w', encoding='utf-8') as f:
        for item in data:
            f.write(json.dumps(item) + '\n')
    return corpus_file

@pytest.fixture
def dummy_tokenizer(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import BPE
    from tokenizers.trainers import BpeTrainer
    
    tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
    trainer = BpeTrainer(vocab_size=100, special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    
    txt_file = tmp_path / "train.txt"
    txt_file.write_text("Hello world this is a test document for pretraining dataset packing. Another short document. Deep learning models require careful data preparation.")
    
    tokenizer.train([str(txt_file)], trainer)
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))
    
    return OrionTokenizer.load(str(tokenizer_path))

def test_dataset_splitting_and_packing(mock_corpus_file, dummy_tokenizer):
    dataset_train = PretrainingDataset(
        data_path=str(mock_corpus_file),
        tokenizer=dummy_tokenizer,
        max_seq_len=10,
        split='train',
        val_ratio=0.33,
        seed=42
    )
    
    dataset_val = PretrainingDataset(
        data_path=str(mock_corpus_file),
        tokenizer=dummy_tokenizer,
        max_seq_len=10,
        split='val',
        val_ratio=0.33,
        seed=42
    )
    
    assert len(dataset_train) > 0 or len(dataset_val) > 0
    
    for sample in dataset_train:
        assert isinstance(sample, torch.Tensor)
        assert sample.shape[0] == 10
        
    for sample in dataset_val:
        assert isinstance(sample, torch.Tensor)
        assert sample.shape[0] == 10
