import os
import json
import random
import logging
from dataclasses import dataclass
from typing import Dict, Any

logging.getLogger("datasets").setLevel(logging.WARNING)

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer

# 你项目里已有的初始化函数
from models.m3_jepa import init_m3jepa
from coco import CocoDataset
from models.model_paths import lm_model_path, vm_model_path


@dataclass
class TrainConfig:
    imag_encoder_name: str
    text_encoder_name: str
    batch_size: int = 4
    num_workers: int = 4
    lr: float = 1e-4
    weight_decay: float = 0.01
    epochs: int = 1
    log_every: int = 10
    device: str = "cuda"
    # MoE / predictor
    num_experts: int = 12
    k: int = 4
    drop: float = 0.1
    predictor_type: str = "moe_mlp"
    hidden_size: int = 256
    # 采样：None 表示使用全部数据
    train_sample_size: int = 5000
    eval_sample_size: int = 500


def main():
    cfg = TrainConfig(
        imag_encoder_name="dinov2-large",
        text_encoder_name="llama-3-8b",
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dataset = CocoDataset(
        tokenizer_name=lm_model_path[cfg.text_encoder_name],
        max_length=64,
        sample_size=cfg.train_sample_size,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True
    )

    model = init_m3jepa(
        cfg.imag_encoder_name,
        cfg.text_encoder_name,
        cfg.num_experts,
        cfg.hidden_size,
        cfg.k,
        cfg.drop,
    ).to(device)

    model.train()

    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=cfg.lr,
        weight_decay=cfg.weight_decay
    )

    tasks = ["image2text", "text2image"]

    global_step = 0
    for epoch in range(cfg.epochs):
        for image_tensors, input_ids, attention_mask in dataloader:
            image_tensors = image_tensors.to(device)
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)

            task = tasks[global_step % 2]

            opt.zero_grad()

            out = model(
                text_input_ids=input_ids,
                text_attention_mask=attention_mask,
                image_pixel_values=image_tensors,
                task=task
            )

            loss = out[0] if isinstance(out, (tuple, list)) else out

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()

            if global_step % cfg.log_every == 0:
                print(f"epoch={epoch} step={global_step} task={task} loss={loss.item():.4f}")

            global_step += 1

        torch.save({"model": model.state_dict()}, "m3jepa_minimal.pth")
        print("Saved: m3jepa_minimal.pth")

    # 释放训练占用的显存，再加载模型做评估
    del model, opt
    torch.cuda.empty_cache()

    print("\n===== Evaluation =====")
    from evaluate import evaluate
    evaluate(
        checkpoint_path="m3jepa_minimal.pth",
        image_encoder_name=cfg.imag_encoder_name,
        text_encoder_name=cfg.text_encoder_name,
        eval_size=cfg.eval_sample_size,
        batch_size=cfg.batch_size,
        num_workers=cfg.num_workers,
        num_experts=cfg.num_experts,
        hidden_size=cfg.hidden_size,
        k=cfg.k,
        drop=cfg.drop,
    )


if __name__ == '__main__':
    main()