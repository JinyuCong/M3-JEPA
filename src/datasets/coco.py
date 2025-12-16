import requests
from PIL import Image
from io import BytesIO

import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from transformers import AutoTokenizer
from datasets import load_dataset


class CocoDataset(Dataset):
    def __init__(self, tokenizer_name: str, max_length: int = 64):
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, use_fast=True)
        self.max_length = max_length
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.data = load_dataset("ChristophSchuhmann/MS_COCO_2017_URL_TEXT")['train']

    def __getitem__(self, idx):
        data_url = self.data[idx]["URL"]
        data_text = self.data[idx]["TEXT"]
        image_tensor = self._load_image_from_url(data_url)
        text_tokens = self.tokenizer(
            data_text,
            max_length=self.max_length,
            return_tensors="pt",
            padding="max_length",
        )

        return {
            "image_tensor": image_tensor,
            "input_ids": text_tokens["input_ids"],
            "attention_mask": text_tokens["attention_mask"],
        }

    def __len__(self):
        return len(self.data)

    def _load_image_from_url(self, url, timeout=10):
        """
        从 URL 读取图片，返回 PIL.Image (RGB)
        """
        response = requests.get(url, timeout=timeout)
        response.raise_for_status()  # 网络错误直接抛异常
        image = Image.open(BytesIO(response.content)).convert("RGB")
        image_tensor = transforms.ToTensor()(image)
        return image_tensor





