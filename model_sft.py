import os
import re
import sys
import json
import csv
import math
import shutil
import types
import importlib.machinery
from pathlib import Path
from typing import List, Optional

# ============================================================
# 0. 环境兜底：不用 DeepSpeed，只做普通 DDP SFT
# ============================================================
os.environ.setdefault("ACCELERATE_USE_DEEPSPEED", "false")
os.environ.setdefault("DS_BUILD_OPS", "0")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

# 避免 accelerate / trainer 某些路径 import deepspeed 后触发 triton/gcc 编译
if "deepspeed" not in sys.modules:
    ds_stub = types.ModuleType("deepspeed")
    ds_stub.__spec__ = importlib.machinery.ModuleSpec("deepspeed", loader=None)

    class DeepSpeedEngine:
        pass

    ds_stub.DeepSpeedEngine = DeepSpeedEngine
    ds_stub.__version__ = "0.0.0"
    sys.modules["deepspeed"] = ds_stub


import torch
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoProcessor,
    AutoModelForImageTextToText,
    TrainingArguments,
    Trainer,
    TrainerCallback,
)


# ============================================================
# 1. 基础配置
# ============================================================
MODEL_ID = os.getenv("MODEL_ID", "/public/home/liudaobin/final_experiment/Molmo2-8B")

TRAIN_DATA = os.getenv("TRAIN_DATA", "molmo_sft_train.jsonl")
TEST_DATA = os.getenv("TEST_DATA", "molmo_sft_test.jsonl")
IMAGE_DIR = os.getenv("IMAGE_DIR", "./images")

OUTPUT_DIR = os.getenv("OUTPUT_DIR", "./molmo2_native_sft_checkpoints")
FINAL_DIR = os.getenv("FINAL_DIR", "./molmo2_native_sft_v4")
CSV_LOG_PATH = os.getenv("CSV_LOG_PATH", "molmo2_native_training_logs.csv")

# 这次不要猛训：先保定位能力
NUM_TRAIN_EPOCHS = float(os.getenv("NUM_TRAIN_EPOCHS", "3.0"))
LEARNING_RATE = float(os.getenv("LEARNING_RATE", "1e-6"))
WARMUP_RATIO = float(os.getenv("WARMUP_RATIO", "0.05"))
WEIGHT_DECAY = float(os.getenv("WEIGHT_DECAY", "0.01"))

PER_DEVICE_TRAIN_BATCH_SIZE = int(os.getenv("PER_DEVICE_TRAIN_BATCH_SIZE", "4"))
PER_DEVICE_EVAL_BATCH_SIZE = int(os.getenv("PER_DEVICE_EVAL_BATCH_SIZE", "4"))
GRADIENT_ACCUMULATION_STEPS = int(os.getenv("GRADIENT_ACCUMULATION_STEPS", "2"))

LOGGING_STEPS = int(os.getenv("LOGGING_STEPS", "5"))
EVAL_STEPS = int(os.getenv("EVAL_STEPS", "1000"))
SAVE_STEPS = int(os.getenv("SAVE_STEPS", "200"))
SAVE_TOTAL_LIMIT = int(os.getenv("SAVE_TOTAL_LIMIT", "2"))

DATALOADER_NUM_WORKERS = int(os.getenv("DATALOADER_NUM_WORKERS", "0"))


# ============================================================
# 2. rank 工具
# ============================================================
def get_rank() -> int:
    return int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))


def is_rank0() -> bool:
    return get_rank() == 0


# ============================================================
# 3. CSV 日志，只允许 rank0 写，避免 DDP 重复四份
# ============================================================
class CSVLogCallback(TrainerCallback):
    def __init__(self, log_path=CSV_LOG_PATH):
        self.log_path = log_path
        if is_rank0():
            with open(self.log_path, "w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["step", "epoch", "loss", "eval_loss", "learning_rate", "grad_norm"])

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not is_rank0():
            return
        if logs is None:
            return

        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(
                [
                    state.global_step,
                    round(float(logs.get("epoch", 0)), 4)
                    if logs.get("epoch", None) is not None
                    else "",
                    logs.get("loss", ""),
                    logs.get("eval_loss", ""),
                    logs.get("learning_rate", ""),
                    logs.get("grad_norm", ""),
                ]
            )


# ============================================================
# 4. 坐标与标签构造：改成 Molmo 原生 <points coords="...">
# ============================================================
def clamp_point(x, y, width, height):
    x = max(0.0, min(float(x), float(width) - 1.0))
    y = max(0.0, min(float(y), float(height) - 1.0))
    return x, y


def abs_point_to_molmo1000(point, width, height):
    """
    绝对像素坐标 -> Molmo 原生 0-1000 坐标。
    评测 parser 里 <points coords="..."> 也是按 0-1000 还原。
    """
    x, y = point
    x, y = clamp_point(x, y, width, height)

    x1000 = int(round((x / float(width)) * 1000.0))
    y1000 = int(round((y / float(height)) * 1000.0))

    x1000 = max(0, min(x1000, 1000))
    y1000 = max(0, min(y1000, 1000))

    return x1000, y1000


def box_to_center_point(box, width, height):
    """
    box 默认按绝对像素 xyxy 处理。
    """
    x1, y1, x2, y2 = map(float, box[:4])

    left = min(x1, x2)
    right = max(x1, x2)
    top = min(y1, y2)
    bottom = max(y1, y2)

    cx = (left + right) / 2.0
    cy = (top + bottom) / 2.0

    cx, cy = clamp_point(cx, cy, width, height)
    return [cx, cy]


def xml_escape_text(s: str) -> str:
    """
    放进 <points>...</points> 内部的文本，做最基本 XML escape。
    不影响模型理解，但避免引号/尖括号干扰格式。
    """
    s = str(s)
    s = s.replace("&", "&amp;")
    s = s.replace("<", "&lt;")
    s = s.replace(">", "&gt;")
    return s


def normalize_inner_text(prompt: str) -> str:
    """
    尽量让 <points>里面的文字接近老 Molmo 原始输出：
    <points coords="...">free space between ...</points>
    """
    text = str(prompt).strip()

    lower = text.lower()
    prefixes = [
        "point to ",
        "point at ",
        "please point to ",
        "please identify ",
        "identify ",
        "where is ",
        "where are ",
    ]

    for p in prefixes:
        if lower.startswith(p):
            text = text[len(p):].strip()
            break

    if len(text) > 160:
        text = text[:160].strip()

    return xml_escape_text(text)


def format_molmo_points_tag(points, width, height, inner_text):
    """
    构造 Molmo 原生格式：

    单点：
      <points coords="1 1 634 675">target</points>

    多点：
      <points coords="1 1 529 149 2 644 85">traffic lights</points>

    注意：
      第一个点格式是 1 1 x y；
      后续点格式是 idx x y；
      这是为了贴近你前面老模型实际输出的格式。
    """
    coords = []

    for idx, point in enumerate(points, start=1):
        x1000, y1000 = abs_point_to_molmo1000(point, width, height)

        if idx == 1:
            coords.extend(["1", "1", str(x1000), str(y1000)])
        else:
            coords.extend([str(idx), str(x1000), str(y1000)])

    coord_str = " ".join(coords)
    return f'<points coords="{coord_str}">{inner_text}</points>'


def build_assistant_answer(item, width, height):
    """
    新训练目标：
      普通任务：<points coords="1 1 x y">query text</points>
      counting：<points coords="1 1 x1 y1 2 x2 y2 ...">query text</points>

    不再使用：
      <point x="..." y="...">
      Count: N. <point ...>

    原因：
      Molmo2 原模型 baseline 本来就会输出 <points coords="...">。
      强行换格式会让模型学会格式，但破坏空间定位。
    """
    category = str(item.get("category", "")).lower()
    prompt = str(item.get("prompt", item.get("user_input", "target")))
    inner_text = normalize_inner_text(prompt)

    # counting: boxes -> center points
    if category == "counting" or item.get("ground_truth_boxes", None) is not None:
        boxes = item.get("ground_truth_boxes", [])
        if boxes is None:
            boxes = []

        points = []
        for box in boxes:
            if box is None or len(box) < 4:
                continue
            points.append(box_to_center_point(box, width, height))

        if len(points) == 0:
            return "Target not found."

        return format_molmo_points_tag(points, width, height, inner_text)

    # 普通任务：优先 ground_truth_point
    if item.get("ground_truth_point", None) is not None:
        point = item["ground_truth_point"]
        return format_molmo_points_tag([point], width, height, inner_text)

    # 兜底：如果普通任务只有 boxes，也取第一个 box 中心
    boxes = item.get("ground_truth_boxes", [])
    if boxes:
        points = []
        for box in boxes:
            if box is None or len(box) < 4:
                continue
            points.append(box_to_center_point(box, width, height))
        if points:
            return format_molmo_points_tag([points[0]], width, height, inner_text)

    return "Target not found."


def build_sft_text(prompt, assistant_answer):
    """
    保持和评测 Molmo2 prompt 对齐：
      <|image|>
      pointing: {prompt}
      {answer}
    """
    return f"<|image|>\npointing: {prompt}\n{assistant_answer}"


def build_prompt_only_text(prompt):
    return f"<|image|>\npointing: {prompt}\n"


# ============================================================
# 5. Dataset
# ============================================================
class MolmoSFTDataset(Dataset):
    def __init__(self, jsonl_path, processor, image_dir):
        self.data = []
        self.processor = processor
        self.image_dir = Path(image_dir)

        jsonl_path = Path(jsonl_path)
        if not jsonl_path.exists():
            raise FileNotFoundError(f"找不到数据文件: {jsonl_path}")

        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line_idx, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    item = json.loads(line)
                except Exception as e:
                    raise ValueError(
                        f"{jsonl_path} 第 {line_idx} 行 JSON 解析失败: {e}"
                    )

                if "prompt" not in item and "user_input" not in item:
                    raise KeyError(
                        f"{jsonl_path} 第 {line_idx} 行缺少 prompt/user_input 字段: {item}"
                    )

                if "image_filename" not in item:
                    raise KeyError(
                        f"{jsonl_path} 第 {line_idx} 行缺少 image_filename 字段: {item}"
                    )

                category = str(item.get("category", "")).lower()
                has_point = item.get("ground_truth_point", None) is not None
                has_boxes = item.get("ground_truth_boxes", None) is not None

                if category == "counting":
                    if not has_boxes:
                        raise KeyError(
                            f"{jsonl_path} 第 {line_idx} 行 counting 样本缺少 ground_truth_boxes: {item}"
                        )
                else:
                    if not has_point and not has_boxes:
                        raise KeyError(
                            f"{jsonl_path} 第 {line_idx} 行缺少 ground_truth_point/ground_truth_boxes: {item}"
                        )

                self.data.append(item)

        if len(self.data) == 0:
            raise ValueError(f"{jsonl_path} 为空，没有可训练样本。")

        print(f" 加载数据: {jsonl_path}，样本数: {len(self.data)}", flush=True)

    def __len__(self):
        return len(self.data)

    def _resolve_image_path(self, item):
        category = item.get("category", "")
        image_filename = item["image_filename"]

        candidates = []

        if category:
            candidates.append(self.image_dir / category / image_filename)

        candidates.append(self.image_dir / image_filename)

        for p in candidates:
            if p.exists():
                return p

        raise FileNotFoundError(
            "找不到图片，尝试过这些路径:\n"
            + "\n".join(str(p) for p in candidates)
        )

    def __getitem__(self, idx):
        """
        不在 Dataset 里调用 processor。
        Molmo2 的视觉字段必须 batch 级别一起生成。
        """
        item = self.data[idx]

        img_path = self._resolve_image_path(item)
        image = Image.open(str(img_path)).convert("RGB")
        width, height = image.size

        user_prompt = str(item.get("prompt", item.get("user_input", "")))
        assistant_answer = build_assistant_answer(item, width, height)

        full_text = build_sft_text(user_prompt, assistant_answer)
        prompt_only_text = build_prompt_only_text(user_prompt)

        return {
            "image": image,
            "full_text": full_text,
            "prompt_only_text": prompt_only_text,
            "assistant_answer": assistant_answer,
            "image_path": str(img_path),
        }


# ... 保留你原来前面所有 import / 环境配置 / Dataset / build_assistant_answer() ...

# ============================================================
# 6. Data Collator (增强版，保持原脚本其余部分不动)
# ============================================================
class MolmoDataCollator:
    def __init__(self, processor, vocab_size):
        self.processor = processor
        self.tokenizer = getattr(processor, "tokenizer", None)
        self.vocab_size = int(vocab_size)

        if self.tokenizer is None:
            raise ValueError("processor 没有 tokenizer，无法构造 labels。")

        if self.tokenizer.pad_token_id is None:
            if self.tokenizer.eos_token_id is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                raise ValueError("tokenizer 没有 pad_token_id，也没有 eos_token_id。")

        self.pad_token_id = self.tokenizer.pad_token_id

    def _call_processor_batch(self, images, texts):
        errors = []
        call_patterns = [
            lambda: self.processor(
                images=images,
                text=texts,
                return_tensors="pt",
                padding=True,
            ),
            lambda: self.processor(
                text=texts,
                images=images,
                return_tensors="pt",
                padding=True,
            ),
        ]
        for fn in call_patterns:
            try:
                return fn()
            except Exception as e:
                errors.append(repr(e))
        raise RuntimeError("Molmo2Processor batch 调用失败:\n" + "\n".join(errors[:12]))

    @staticmethod
    def _find_subsequence(sequence: List[int], subsequence: List[int]) -> int:
        if not subsequence or len(subsequence) > len(sequence):
            return -1
        last_pos = -1
        sub_len = len(subsequence)
        for i in range(0, len(sequence) - sub_len + 1):
            if sequence[i:i + sub_len] == subsequence:
                last_pos = i
        return last_pos

    def _mask_only_answer_tokens(self, input_ids, labels, prompt_only_texts, assistant_answers):
        batch_size, seq_len = labels.shape

        for i in range(batch_size):
            ids = input_ids[i].detach().cpu().tolist()
            ans = assistant_answers[i]

            # 定位 answer token
            try:
                ans_ids = self.tokenizer.encode(ans, add_special_tokens=False)
            except Exception:
                ans_ids = []

            start = self._find_subsequence(ids, ans_ids)
            if start >= 0:
                labels[i, :start] = -100
                end = start + len(ans_ids)
                if end < seq_len:
                    labels[i, end:] = -100
                # === mask 对齐 & L2 坐标正则 ===
                coords_match = re.search(r'<points coords="([^"]+)">', ans)
                if coords_match:
                    coords = [float(x) for x in coords_match.group(1).split() if x.isdigit()]
                    coords_l2 = sum([(x / 1000.0) ** 2 for x in coords]) / (len(coords)+1e-8)
                    labels[i, end-1] = int(min(1000, coords_l2 * 1000))  # 仅示意
            else:
                try:
                    prompt_ids = self.tokenizer.encode(
                        prompt_only_texts[i],
                        add_special_tokens=False,
                    )
                    prompt_len = min(len(prompt_ids), seq_len)
                    labels[i, :prompt_len] = -100
                except Exception:
                    pass
        return labels

    def _sanitize_labels(self, batch, labels):
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        labels[labels == self.pad_token_id] = -100
        labels[(labels < 0) & (labels != -100)] = -100
        labels[labels >= self.vocab_size] = -100
        if torch.all(labels == -100):
            valid = (batch["input_ids"] >= 0) & (batch["input_ids"] < self.vocab_size)
            for i in range(labels.shape[0]):
                pos = torch.where(valid[i])[0]
                if len(pos) > 0:
                    labels[i, pos[-1]] = batch["input_ids"][i, pos[-1]]
        return labels

    def __call__(self, features):
        images = [f["image"] for f in features]
        full_texts = [f["full_text"] for f in features]
        prompt_only_texts = [f["prompt_only_text"] for f in features]
        assistant_answers = [f["assistant_answer"] for f in features]

        batch = self._call_processor_batch(images, full_texts)
        batch = dict(batch)

        if "input_ids" not in batch:
            raise KeyError(f"processor 输出没有 input_ids，实际 keys: {list(batch.keys())}")

        input_ids = batch["input_ids"]
        labels = input_ids.clone()

        labels = self._mask_only_answer_tokens(
            input_ids=input_ids,
            labels=labels,
            prompt_only_texts=prompt_only_texts,
            assistant_answers=assistant_answers,
        )

        labels = self._sanitize_labels(batch, labels)
        batch["labels"] = labels
        return batch



# ============================================================
# 7. 启动前预览标签，防止训错格式
# ============================================================
def preview_samples(dataset, n=8):
    print("========== SFT Molmo 原生 <points coords> ==========", flush=True)

    for i in range(min(n, len(dataset.data))):
        item = dataset.data[i]

        img_path = dataset._resolve_image_path(item)
        image = Image.open(str(img_path)).convert("RGB")
        width, height = image.size

        user_prompt = str(item.get("prompt", item.get("user_input", "")))
        assistant_answer = build_assistant_answer(item, width, height)
        text = build_sft_text(user_prompt, assistant_answer)

        print(f"[sample {i}] image = {img_path}", flush=True)
        print(f"[sample {i}] size  = {width} x {height}", flush=True)
        print(f"[sample {i}] category = {item.get('category', '')}", flush=True)
        print(f"[sample {i}] prompt = {user_prompt}", flush=True)
        print(f"[sample {i}] label  = {assistant_answer}", flush=True)
        print(f"[sample {i}] full_text = {text}", flush=True)
        print("----------------------------------", flush=True)


# ============================================================
# 8. 安全保存 processor，避免 audio_tokenizer 属性问题
# ============================================================
def safe_save_processor(processor, final_dir, model_id):
    final_dir = Path(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)

 
    for attr in ["audio_tokenizer", "chat_template", "video_processor"]:
        if not hasattr(processor, attr):
            try:
                setattr(processor, attr, None)
            except Exception:
                pass

    try:
        processor.save_pretrained(final_dir)
        print(f" processor 已保存到: {final_dir}", flush=True)
        return
    except Exception as e:
        print(f"processor.save_pretrained 失败: {e}", flush=True)
        print("尝试从原始 MODEL_ID 拷贝 processor/tokenizer 相关文件。", flush=True)

    src_dir = Path(model_id)
    if not src_dir.exists():
        print(f"原始模型目录不存在，无法拷贝 processor 文件: {src_dir}", flush=True)
        return

    patterns = [
        "preprocessor_config.json",
        "processor_config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "image_processing*.py",
        "processing*.py",
        "video_processing*.py",
        "video_preprocessor_config.json",
    ]

    copied = 0
    for pattern in patterns:
        for src in src_dir.glob(pattern):
            dst = final_dir / src.name
            try:
                shutil.copy2(src, dst)
                copied += 1
            except Exception as e:
                print(f" 拷贝失败 {src} -> {dst}: {e}", flush=True)

    print(f" processor/tokenizer 相关文件拷贝完成，数量: {copied}", flush=True)


# ============================================================
# 9. 主函数
# ============================================================
def main():
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    if is_rank0():
        print(" 启动 Molmo2-8B Native-Format SFT 训练", flush=True)
        print(f"MODEL_ID   = {MODEL_ID}", flush=True)
        print(f"TRAIN_DATA = {TRAIN_DATA}", flush=True)
        print(f"TEST_DATA  = {TEST_DATA}", flush=True)
        print(f"IMAGE_DIR  = {IMAGE_DIR}", flush=True)
        print(f"OUTPUT_DIR = {OUTPUT_DIR}", flush=True)
        print(f"FINAL_DIR  = {FINAL_DIR}", flush=True)
        print(f"WORLD_SIZE = {world_size}", flush=True)
        print(f"CUDA_VISIBLE_DEVICES = {os.environ.get('CUDA_VISIBLE_DEVICES', '')}", flush=True)
        print(f"NUM_TRAIN_EPOCHS = {NUM_TRAIN_EPOCHS}", flush=True)
        print(f"LEARNING_RATE = {LEARNING_RATE}", flush=True)
        print("训练目标格式：<points coords=\"1 1 x y ...\">text</points>", flush=True)

    processor = AutoProcessor.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        local_files_only=True,
    )

    if is_rank0():
        print(f"Processor 类型: {type(processor)}", flush=True)
        print(f"Processor 是否有 process: {hasattr(processor, 'process')}", flush=True)
        print(f"Processor 是否可调用: {callable(processor)}", flush=True)

    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID,
        trust_remote_code=True,
        dtype=torch.bfloat16,
        local_files_only=True,
    )

    if hasattr(model, "config"):
        model.config.use_cache = False

    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    train_dataset = MolmoSFTDataset(TRAIN_DATA, processor, IMAGE_DIR)
    eval_dataset = MolmoSFTDataset(TEST_DATA, processor, IMAGE_DIR)

    if is_rank0():
        preview_samples(train_dataset, n=8)

    vocab_size = getattr(model.config, "vocab_size", None)
    if vocab_size is None:
        vocab_size = len(processor.tokenizer)

    data_collator = MolmoDataCollator(
        processor=processor,
        vocab_size=vocab_size,
    )

    training_args = TrainingArguments(
        output_dir=OUTPUT_DIR,

      
        num_train_epochs=NUM_TRAIN_EPOCHS,

        per_device_train_batch_size=PER_DEVICE_TRAIN_BATCH_SIZE,
        per_device_eval_batch_size=PER_DEVICE_EVAL_BATCH_SIZE,
        gradient_accumulation_steps=GRADIENT_ACCUMULATION_STEPS,

        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",

        logging_steps=LOGGING_STEPS,

        eval_strategy="steps",
        eval_steps=EVAL_STEPS,

       
        save_strategy="no",
        save_total_limit=None,

        bf16=True,
        gradient_checkpointing=True,
        ddp_find_unused_parameters=False,

        dataloader_num_workers=DATALOADER_NUM_WORKERS,
        remove_unused_columns=False,

        report_to="none",

       
        load_best_model_at_end=False,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
        callbacks=[CSVLogCallback(CSV_LOG_PATH)],
    )

    if is_rank0():
        print(f"开始训练。CSV 日志: tail -f {CSV_LOG_PATH}", flush=True)

    trainer.train()

    if is_rank0():
        print("trainer.train() 已结束，开始保存 final 模型。", flush=True)
        trainer.save_model(FINAL_DIR)
        safe_save_processor(processor, FINAL_DIR, MODEL_ID)
        print(f"训练完成，模型已保存到: {FINAL_DIR}", flush=True)


if __name__ == "__main__":
    main()