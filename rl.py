
# -*- coding: utf-8 -*-
import os


os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NCCL_P2P_DISABLE", "1")
os.environ.setdefault("NCCL_IB_DISABLE", "1")

import sys
import json
import csv
import re
import random
import math
import shutil
import warnings
from pathlib import Path
from typing import List, Dict, Tuple, Any, Optional, Union

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import Dataset, DataLoader

from scipy.optimize import linear_sum_assignment
from transformers import AutoProcessor, AutoModelForImageTextToText


GLOBAL_SEED = 42
random.seed(GLOBAL_SEED)
np.random.seed(GLOBAL_SEED)
torch.manual_seed(GLOBAL_SEED)
torch.cuda.manual_seed_all(GLOBAL_SEED)


MODEL_ID = "/public/home/liudaobin/final_experiment/molmo2_native_sft_v4"
TRAIN_JSON = "/public/home/liudaobin/final_experiment/molmo_sft_train.jsonl"
IMAGE_DIR = "/public/home/liudaobin/final_experiment/images"
MASK_DIR = "/public/home/liudaobin/final_experiment/masks"

OUTPUT_DIR = "/public/home/liudaobin/final_experiment/molmo2_grpo_final_dance_anchor"

LEARNING_RATE = 1e-6
SAVE_STEPS = 500

# 按你的要求保持 4
GROUP_SIZE = 4
MAX_NEW_TOKENS = 48


NON_A_KEEP_PROB = 0.35


SFT_ANCHOR_WEIGHT = 0.10

from accelerate import Accelerator
accelerator = Accelerator()
DEVICE = accelerator.device


def box_to_centroid(box):
    x1, y1, x2, y2 = map(float, box[:4])
    return (x1 + x2) / 2.0, (y1 + y2) / 2.0


def point_to_1000_xy(point, width, height):
    x, y = float(point[0]), float(point[1])
    x1000 = max(0.0, min(1000.0, x / float(width) * 1000.0))
    y1000 = max(0.0, min(1000.0, y / float(height) * 1000.0))
    return x1000, y1000


def build_target_points_text(sample):
    """
    构造标准目标点输出，用作 SFT anchor。
    保持你解析器需要的格式：
    第一个点：1 1 x y
    后续点：2 x y 3 x y ...
    """
    image = sample["image"]
    width, height = image.size

    points = []

    if sample.get("gt_point") is not None:
        points.append(sample["gt_point"])
    elif sample.get("gt_centroids"):
        points.extend(sample["gt_centroids"])

    if len(points) == 0:
        return None

    coord_tokens = []

    for idx, pt in enumerate(points, start=1):
        x1000, y1000 = point_to_1000_xy(pt, width, height)

        if idx == 1:
            coord_tokens.extend(["1", "1", f"{x1000:.1f}", f"{y1000:.1f}"])
        else:
            coord_tokens.extend([str(idx), f"{x1000:.1f}", f"{y1000:.1f}"])

    coords = " ".join(coord_tokens)
    return f'<points coords="{coords}"></points>'


def parse_molmo_points(molmo_output, width, height):
    coords_match = re.search(r'<points coords="([^"]+)">', molmo_output)
    pixel_preds = []

    if coords_match:
        tokens = coords_match.group(1).strip().split()

        if len(tokens) >= 4 and tokens[0] == "1" and tokens[1] == "1":
            try:
                pixel_preds.append((
                    (float(tokens[2]) / 1000.0) * width,
                    (float(tokens[3]) / 1000.0) * height
                ))
            except ValueError:
                pass

            expected_counter = 2
            ptr = 4

            while ptr + 2 < len(tokens):
                if tokens[ptr] == str(expected_counter):
                    try:
                        pixel_preds.append((
                            (float(tokens[ptr + 1]) / 1000.0) * width,
                            (float(tokens[ptr + 2]) / 1000.0) * height
                        ))
                    except ValueError:
                        pass

                    expected_counter += 1
                    ptr += 3
                else:
                    break

    return pixel_preds


def safe_token_ce_loss_values(shift_logits, shift_labels):
    """
    修复 CUDA device-side assert 的关键函数。

    原因：
    Molmo / processor 里可能存在 image token / special token，
    这些 token id 可能 >= logits vocab size。
    直接 CrossEntropyLoss 会触发：
    cur_target >= 0 && cur_target < n_classes failed

    做法：
    只保留 [0, vocab_size) 范围内的 label。
    非法 label 设置为 -100 并 ignore。
    """
    if shift_logits is None or shift_labels is None:
        return None

    if shift_logits.numel() == 0 or shift_labels.numel() == 0:
        return None

    # 长度保险，对齐 seq_len
    seq_len = min(shift_logits.shape[0], shift_labels.shape[0])
    if seq_len <= 0:
        return None

    shift_logits = shift_logits[:seq_len]
    shift_labels = shift_labels[:seq_len]

    vocab_size = shift_logits.shape[-1]
    valid_mask = (shift_labels >= 0) & (shift_labels < vocab_size)

    if valid_mask.sum().item() == 0:
        return None

    safe_labels = shift_labels.clone()
    safe_labels[~valid_mask] = -100

    loss_fct = torch.nn.CrossEntropyLoss(
        reduction="none",
        ignore_index=-100
    )

    losses = loss_fct(shift_logits, safe_labels)

    return losses[valid_mask]


# ============================================================
# 3. Dataset：A 全保留 + 非 A 混入
#    注意：这里用固定 rng，不用全局 random.random()
#    这样多卡每个 rank 得到的数据集长度一致
# ============================================================
class MolmoRLDataset(Dataset):
    def __init__(self, jsonl_path, image_dir, mask_dir):
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.data = []

        a_items = []
        non_a_items = []

        rng = random.Random(GLOBAL_SEED)

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                q = str(item.get("quality_level", "")).upper()

                if q == "A":
                    a_items.append(item)
                else:
                    if rng.random() < NON_A_KEEP_PROB:
                        non_a_items.append(item)

        self.data = a_items + non_a_items
        rng.shuffle(self.data)

        print(
            f"[Dataset] Final Dance Mixed Data | "
            f"A={len(a_items)} | sampled_non_A={len(non_a_items)} | "
            f"total={len(self.data)} | NON_A_KEEP_PROB={NON_A_KEEP_PROB}",
            flush=True
        )

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item = self.data[idx]
        img_filename = item["image_filename"]
        category = str(item.get("category", "")).lower()

        img_path = self.image_dir / img_filename
        if not img_path.exists() and category:
            img_path = self.image_dir / category / img_filename

        mask_path = self.mask_dir / item["mask_filename"]
        image = Image.open(img_path).convert("RGB")

        mask_img = Image.open(mask_path).convert("L")
        mask_tensor = torch.tensor(np.array(mask_img)) > 127

        raw_prompt = item.get("prompt", item.get("user_input", ""))
        prompt = f"<|image|>\npointing: {raw_prompt}\n"

        gt_centroids = []
        gt_boxes = item.get("ground_truth_boxes", [])

        if gt_boxes is not None:
            for box in gt_boxes:
                if box and len(box) >= 4:
                    gt_centroids.append(box_to_centroid(box))

        gt_point = item.get("ground_truth_point", None)

        return {
            "image": image,
            "mask": mask_tensor,
            "prompt": prompt,
            "category": category,
            "quality_level": str(item.get("quality_level", "")),
            "gt_centroids": gt_centroids,
            "gt_count": len(gt_centroids),
            "gt_point": gt_point,
        }

# ============================================================
# 4. 初始化模型
# ============================================================
processor = AutoProcessor.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    local_files_only=True
)

model = AutoModelForImageTextToText.from_pretrained(
    MODEL_ID,
    trust_remote_code=True,
    torch_dtype=torch.bfloat16
)

model.train()

optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

dataset = MolmoRLDataset(TRAIN_JSON, IMAGE_DIR, MASK_DIR)

def collate_fn(batch):
    return batch

dataloader = DataLoader(
    dataset,
    batch_size=1,
    shuffle=True,
    collate_fn=collate_fn
)

model, optimizer, dataloader = accelerator.prepare(model, optimizer, dataloader)

if accelerator.is_main_process:
    print(
        f"\n[GRPO + SFT Anchor  epoch]\n"
        f"MODEL_ID: {MODEL_ID}\n"
        f"OUTPUT_DIR: {OUTPUT_DIR}\n"
        f"GROUP_SIZE={GROUP_SIZE} | LR={LEARNING_RATE} | "
        f"MAX_NEW_TOKENS={MAX_NEW_TOKENS} | "
        f"SFT_ANCHOR_WEIGHT={SFT_ANCHOR_WEIGHT} | "
        f"TOTAL_STEPS≈{len(dataloader)}\n",
        flush=True
    )

# ============================================================
# 5. SFT anchor loss
# ============================================================
def compute_sft_anchor_loss(model, sample):
    target_text = build_target_points_text(sample)

    if target_text is None:
        return None

    full_text = f"{sample['prompt']}\n{target_text}"

    if hasattr(processor, 'process'):
        forward_inputs = processor.process(
            images=[sample["image"]],
            text=full_text
        )
        forward_inputs = {
            k: v.to(DEVICE).unsqueeze(0)
            for k, v in forward_inputs.items()
        }
    else:
        forward_inputs = processor(
            images=[sample["image"]],
            text=full_text,
            return_tensors="pt"
        )
        forward_inputs = {
            k: v.to(DEVICE)
            for k, v in forward_inputs.items()
        }

    if "labels" in forward_inputs:
        del forward_inputs["labels"]

    model_outputs = model(**forward_inputs)
    logits = model_outputs.logits[0]

    full_ids_len = forward_inputs["input_ids"].shape[1]

    target_ids = processor.tokenizer(
        target_text,
        add_special_tokens=False,
        return_tensors="pt"
    )["input_ids"][0].to(DEVICE)

    target_len = target_ids.shape[0]
    start_idx = max(1, full_ids_len - target_len)

    shift_logits = logits[start_idx - 1: full_ids_len - 1, :].contiguous()
    shift_labels = forward_inputs["input_ids"][0, start_idx:].contiguous()

    if shift_logits.shape[0] == 0 or shift_labels.shape[0] == 0:
        return None

    ce_values = safe_token_ce_loss_values(shift_logits, shift_labels)
    if ce_values is None:
        return None

    sft_loss = ce_values.mean()
    return sft_loss

# ============================================================
# 6. 训练 Loop：不设置 MAX_STEPS，完整跑完一个 epoch
# ============================================================
step = 0

for epoch in range(1):
    for batch in dataloader:
        sample = batch[0]
        optimizer.zero_grad()

        if hasattr(processor, 'process'):
            inputs = processor.process(
                images=[sample["image"]],
                text=sample["prompt"]
            )
            inputs = {
                k: v.to(DEVICE).unsqueeze(0)
                for k, v in inputs.items()
            }
        else:
            inputs = processor(
                images=[sample["image"]],
                text=sample["prompt"],
                return_tensors="pt"
            )
            inputs = {
                k: v.to(DEVICE)
                for k, v in inputs.items()
            }

        input_len = inputs["input_ids"].shape[1]

        group_outputs = []
        group_molmo_outputs = []

        with torch.no_grad():
            unwrapped_model = accelerator.unwrap_model(model)

            try:
                outputs = unwrapped_model.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=True,
                    temperature=0.7,
                    num_return_sequences=GROUP_SIZE,
                    pad_token_id=processor.tokenizer.eos_token_id
                )

                for g in range(outputs.shape[0]):
                    resp_tokens = outputs[g, input_len:]
                    group_outputs.append(resp_tokens)
                    group_molmo_outputs.append(
                        processor.tokenizer.decode(
                            resp_tokens,
                            skip_special_tokens=True
                        )
                    )

            except Exception as e:
                if accelerator.is_main_process:
                    print(
                        f"[WARN] batched generate failed, fallback to loop generate: {repr(e)}",
                        flush=True
                    )

                for _ in range(GROUP_SIZE):
                    outputs = unwrapped_model.generate(
                        **inputs,
                        max_new_tokens=MAX_NEW_TOKENS,
                        do_sample=True,
                        temperature=0.7,
                        pad_token_id=processor.tokenizer.eos_token_id
                    )

                    resp_tokens = outputs[0, input_len:]
                    group_outputs.append(resp_tokens)
                    group_molmo_outputs.append(
                        processor.tokenizer.decode(
                            resp_tokens,
                            skip_special_tokens=True
                        )
                    )

        group_rewards = []
        width, height = sample["image"].size
        category = sample["category"]
        gt_count = sample["gt_count"]
        gt_centroids = sample["gt_centroids"]
        mask = sample["mask"].to(DEVICE)
        mask_h, mask_w = mask.shape

        for molmo_output in group_molmo_outputs:
            pixel_preds = parse_molmo_points(molmo_output, width, height)
            pred_count = len(pixel_preds)

            if category == "counting":
                if pred_count == 0:
                    r_score = -1.5
                else:
                    if len(gt_centroids) == 0:
                        r_score = -1.0
                    else:
                        cost_matrix = np.zeros((pred_count, len(gt_centroids)))

                        for p_idx, (px, py) in enumerate(pixel_preds):
                            for g_idx, (cx, cy) in enumerate(gt_centroids):
                                cost_matrix[p_idx, g_idx] = math.sqrt(
                                    (cx - px) ** 2 + (cy - py) ** 2
                                )

                        row_ind, col_ind = linear_sum_assignment(cost_matrix)

                        spatial_scores = []
                        for r, c in zip(row_ind, col_ind):
                            min_dist = cost_matrix[r, c]
                            score = max(-1.0, 1.0 - (min_dist / 50.0))
                            spatial_scores.append(score)

                        unmatched_count = pred_count - len(row_ind)
                        spatial_scores.extend([-1.0] * unmatched_count)

                        quantity_score = 1.0 - abs(pred_count - gt_count) * 0.4
                        avg_spatial_score = sum(spatial_scores) / len(spatial_scores)

                        r_score = 0.4 * quantity_score + 0.6 * avg_spatial_score
                        r_score = max(-1.5, r_score)

            else:
                if pred_count == 1:
                    px, py = pixel_preds[0]

                    if (
                        0 <= int(py) < mask_h
                        and 0 <= int(px) < mask_w
                        and mask[int(py), int(px)].item()
                    ):
                        r_score = 1.0
                    else:
                        mask_indices = torch.nonzero(mask)

                        if len(mask_indices) > 0:
                            dist = torch.sqrt(
                                (mask_indices[:, 0] - py) ** 2
                                + (mask_indices[:, 1] - px) ** 2
                            )
                            r_score = max(
                                -1.0,
                                1.0 - (torch.min(dist).item() / 50.0)
                            )
                        else:
                            r_score = -1.0

                elif pred_count > 1:
                    r_score = -1.2
                else:
                    r_score = -1.5

            group_rewards.append(r_score)

        rewards_tensor = torch.tensor(group_rewards, dtype=torch.float32)
        mean_r = rewards_tensor.mean()
        std_r = rewards_tensor.std(unbiased=False) + 1e-8
        group_advantages = ((rewards_tensor - mean_r) / std_r).tolist()

        total_grpo_loss_value = 0.0
        valid_grpo_terms = 0

        for g_idx in range(len(group_outputs)):
            resp_tokens = group_outputs[g_idx]
            molmo_out = group_molmo_outputs[g_idx]
            adv = group_advantages[g_idx]

            if resp_tokens.shape[0] > 0:
                full_text = f"{sample['prompt']}\n{molmo_out}"

                if hasattr(processor, 'process'):
                    forward_inputs = processor.process(
                        images=[sample["image"]],
                        text=full_text
                    )
                    forward_inputs = {
                        k: v.to(DEVICE).unsqueeze(0)
                        for k, v in forward_inputs.items()
                    }
                else:
                    forward_inputs = processor(
                        images=[sample["image"]],
                        text=full_text,
                        return_tensors="pt"
                    )
                    forward_inputs = {
                        k: v.to(DEVICE)
                        for k, v in forward_inputs.items()
                    }

                if "labels" in forward_inputs:
                    del forward_inputs["labels"]

                model_outputs = model(**forward_inputs)
                logits = model_outputs.logits[0]

                full_ids_len = forward_inputs["input_ids"].shape[1]
                response_len = resp_tokens.shape[0]
                start_idx = full_ids_len - response_len

                shift_logits = logits[start_idx - 1: full_ids_len - 1, :].contiguous()
                shift_labels = forward_inputs["input_ids"][0, start_idx:].contiguous()

                ce_values = safe_token_ce_loss_values(shift_logits, shift_labels)

                if ce_values is None:
                    continue

                mean_log_prob = -ce_values.mean()

                grpo_loss = -mean_log_prob * adv
                accelerator.backward(grpo_loss)

                total_grpo_loss_value += float(grpo_loss.detach().cpu().item())
                valid_grpo_terms += 1

        sft_loss = compute_sft_anchor_loss(model, sample)

        if sft_loss is not None and SFT_ANCHOR_WEIGHT > 0:
            anchor_loss = SFT_ANCHOR_WEIGHT * sft_loss
            accelerator.backward(anchor_loss)
            sft_loss_value = float(sft_loss.detach().cpu().item())
        else:
            sft_loss_value = 0.0

        optimizer.step()
        step += 1

        if step % 5 == 0 and accelerator.is_main_process:
            print(
                f" Step {step}/{len(dataloader)} | "
                f"Task: {category.upper()} | "
                f"Q: {sample.get('quality_level', '')} | "
                f"RewardMean: {mean_r:.3f} | "
                f"RewardStd: {std_r:.3f} | "
                f"GRPO_LossSum: {total_grpo_loss_value:.4f} | "
                f"ValidGRPO: {valid_grpo_terms}/{len(group_outputs)} | "
                f"SFT_Loss: {sft_loss_value:.4f}",
                flush=True
            )

        if step % SAVE_STEPS == 0:
            accelerator.wait_for_everyone()

            if accelerator.is_main_process:
                save_dir = f"{OUTPUT_DIR}_step{step}"
                final_model = accelerator.unwrap_model(model)
                final_model.save_pretrained(save_dir, save_functional=True)

                for attr in ["audio_tokenizer", "chat_template", "video_processor"]:
                    if not hasattr(processor, attr):
                        setattr(processor, attr, None)

                processor.save_pretrained(save_dir)
                print(f"[SAVE] Saved checkpoint to {save_dir}", flush=True)

# ============================================================
# 7. 最终保存
# ============================================================
accelerator.wait_for_everyone()

if accelerator.is_main_process:
    final_model = accelerator.unwrap_model(model)
    final_model.save_pretrained(OUTPUT_DIR, save_functional=True)

    for attr in ["audio_tokenizer", "chat_template", "video_processor"]:
        if not hasattr(processor, attr):
            setattr(processor, attr, None)

    processor.save_pretrained(OUTPUT_DIR)

    print(
        f"\n训练结束，模型已保存到: {OUTPUT_DIR}\n",
        flush=True
    )