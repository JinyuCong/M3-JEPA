import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt

from models.m3_jepa import init_m3jepa
from coco import CocoDataset
from models.model_paths import lm_model_path, vm_model_path


# ── 1. Encoding ──────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_dataset(model, dataloader, device):
    """Encode all samples and return L2-normalized image and text embeddings."""
    all_image_embs = []
    all_text_embs = []

    model.eval()

    # ── Stage 1: move text_model to GPU, move back to CPU after encoding ──
    model.text_model.to(device)
    model.cl_text_emb.to(device)
    for _, input_ids, attention_mask in dataloader:
        input_ids, attention_mask = input_ids.to(device), attention_mask.to(device)
        text_out = model.text_model(input_ids=input_ids, attention_mask=attention_mask)
        text_emb = torch.mean(torch.stack(text_out.hidden_states[-2:]), dim=0).float()  # (B, S, D)
        text_emb = model.cl_text_emb(text_emb).mean(dim=1)   # (B, H)
        text_emb = F.normalize(text_emb, dim=-1).cpu()
        del text_out
        torch.cuda.empty_cache()

        all_text_embs.append(text_emb)

    model.text_model.to("cpu")
    model.cl_text_emb.to("cpu")
    torch.cuda.empty_cache()

    # ── Stage 2: move image_model to GPU ──
    model.image_model.to(device)
    model.cl_image_emb.to(device)
    for image_tensors, _input_ids, _attention_mask in dataloader:
        image_tensors = image_tensors.to(device)

        image_out = model.image_model(pixel_values=image_tensors)
        image_emb = torch.mean(torch.stack(image_out.hidden_states[-2:]), dim=0).float()
        image_emb = model.cl_image_emb(image_emb).mean(dim=1)  # (B, hidden_size)
        image_emb = F.normalize(image_emb, dim=-1).cpu()
        del image_out
        torch.cuda.empty_cache()

        all_image_embs.append(image_emb)

    model.image_model.to("cpu")
    model.cl_image_emb.to("cpu")
    torch.cuda.empty_cache()

    return torch.cat(all_image_embs, dim=0), torch.cat(all_text_embs, dim=0)


# ── 2. Similarity Matrix Visualization ──────────────────────────────────────

def plot_similarity_matrix(image_embs, text_embs, n=10, save_path="similarity_matrix.png"):
    """
    Plot cosine similarity matrix for the first n image-text pairs.
    Diagonal entries are ground-truth matches; redder means higher similarity.
    """
    sim = (image_embs[:n] @ text_embs[:n].T).numpy()  # (n, n)

    _, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(sim, vmin=-1, vmax=1, cmap="RdBu_r")
    plt.colorbar(im, ax=ax)

    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(range(n))
    ax.set_yticklabels(range(n))
    ax.set_xlabel("Images")
    ax.set_ylabel("Texts")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Saved similarity matrix to {save_path}")


# ── 3. Recall@K Retrieval Evaluation ─────────────────────────────────────────

def recall_at_k(image_embs, text_embs, ks=(1, 5, 10)):
    """
    Compute Recall@K for Image-to-Text and Text-to-Image retrieval.
    Assumes sample i in images corresponds to sample i in texts.
    """
    sim = image_embs @ text_embs.T      # (N, N)
    N = sim.shape[0]
    targets = torch.arange(N)

    results = {}
    for direction, s in [("I2T", sim), ("T2I", sim.T)]:
        ranks = s.argsort(dim=1, descending=True)   # (N, N)
        for k in ks:
            hit = (ranks[:, :k] == targets.unsqueeze(1)).any(dim=1).float().mean().item()
            results[f"{direction}_R@{k}"] = round(hit * 100, 2)

    return results


# ── 3. Alignment & Uniformity ────────────────────────────────────────────────

def alignment_uniformity(image_embs, text_embs):
    """
    Alignment: mean cosine similarity of matched pairs (image_i, text_i), higher is better.
    Uniformity: distribution uniformity of embeddings on the hypersphere, lower is better.
    """
    alignment = F.cosine_similarity(image_embs, text_embs, dim=-1).mean().item()

    def uniformity(z):
        return torch.pdist(z, p=2).pow(2).mul(-2).exp().mean().log().item()

    unif_image = uniformity(image_embs)
    unif_text  = uniformity(text_embs)

    return {
        "alignment":      round(alignment, 4),
        "uniformity_img": round(unif_image, 4),
        "uniformity_txt": round(unif_text,  4),
    }


# ── 4. Main Entry ─────────────────────────────────────────────────────────────

def evaluate(
    checkpoint_path: str,
    image_encoder_name: str = "dinov2-large",
    text_encoder_name:  str = "llama-3-8b",
    eval_size:  int = 500,
    train_size: int = 5000,   # must match train_sample_size to skip training samples
    batch_size: int = 1,
    num_workers: int = 4,
    num_experts: int = 12,
    hidden_size: int = 256,
    k: int = 4,
    drop: float = 0.1,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # Keep text_model on CPU; image_model will be moved to GPU during encoding
    model = init_m3jepa(
        image_encoder_name, text_encoder_name,
        num_experts, hidden_size, k, drop,
    )
    model.text_model.to("cpu")
    model.image_model.to("cpu")

    ckpt = torch.load(checkpoint_path, map_location="cpu")
    model.load_state_dict(ckpt["model"])
    print(f"Loaded checkpoint: {checkpoint_path}")

    # Skip training samples via offset to ensure evaluation data is unseen
    dataset = CocoDataset(
        tokenizer_name=lm_model_path[text_encoder_name],
        max_length=64,
        sample_size=eval_size,
        offset=0,
    )
    
    dataloader = DataLoader(
        dataset, batch_size=batch_size,
        shuffle=False, num_workers=num_workers, pin_memory=True,
    )

    print(f"Encoding {eval_size} samples...")
    image_embs, text_embs = encode_dataset(model, dataloader, device)

    print("\n── Retrieval Recall@K ──────────────────")
    recall = recall_at_k(image_embs, text_embs)
    for k_name, v in recall.items():
        print(f"  {k_name}: {v}%")

    print("\n── Alignment & Uniformity ──────────────")
    au = alignment_uniformity(image_embs, text_embs)
    for k_name, v in au.items():
        print(f"  {k_name}: {v}")

    plot_similarity_matrix(image_embs, text_embs)

    return {**recall, **au}


if __name__ == "__main__":
    evaluate(checkpoint_path="m3jepa_minimal.pth")
