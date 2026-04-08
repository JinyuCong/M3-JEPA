import hashlib
import logging
import os
from io import BytesIO

import requests
import torch
from PIL import Image
from datasets import load_dataset
from torch.utils.data import Dataset
from torchvision import transforms
from transformers import AutoTokenizer

logger = logging.getLogger(__name__)

IMAGE_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


class CocoDataset(Dataset):
    def __init__(
        self,
        tokenizer_name: str,
        max_length: int = 64,
        sample_size: int = None,
        offset: int = 0,
        cache_dir: str = "./image_cache",
    ):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
        self.max_length = max_length
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        full_data = load_dataset("ChristophSchuhmann/MS_COCO_2017_URL_TEXT")['train']
        # Shuffle first, then skip train samples via offset to avoid train/eval overlap
        full_data = full_data.shuffle(seed=42)
        if sample_size is not None:
            full_data = full_data.select(range(offset, offset + sample_size))
        elif offset > 0:
            full_data = full_data.select(range(offset, len(full_data)))
        self.data = full_data

    def __getitem__(self, idx):
        data_url = self.data[idx]["URL"]
        data_text = self.data[idx]["TEXT"]

        image_tensor = self._load_image(data_url)
        # On network failure, return zero tensor as placeholder
        if image_tensor is None:
            image_tensor = torch.zeros(3, 224, 224)

        text_tokens = self.tokenizer(
            data_text,
            max_length=self.max_length,
            return_tensors="pt",
            padding="max_length",
            truncation=True,
        )

        return (
            image_tensor,
            text_tokens["input_ids"].squeeze(0),
            text_tokens["attention_mask"].squeeze(0),
        )

    def __len__(self):
        return len(self.data)

    def _load_image(self, url: str):
        # Use MD5 of URL as filename to avoid duplicate downloads
        cache_path = os.path.join(
            self.cache_dir,
            hashlib.md5(url.encode()).hexdigest() + ".jpg"
        )

        if os.path.exists(cache_path):
            try:
                image = Image.open(cache_path).convert("RGB")
                return IMAGE_TRANSFORM(image)
            except Exception:
                os.remove(cache_path)  # Corrupted cache file, remove and re-download

        try:
            response = requests.get(url, timeout=15)
            response.raise_for_status()
            image = Image.open(BytesIO(response.content)).convert("RGB")
            image.save(cache_path)
            return IMAGE_TRANSFORM(image)
        except Exception as e:
            logger.warning(f"Failed to load image from {url}: {e}")
            return None
