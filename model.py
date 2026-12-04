"""Model loading, output parsing and drawing. Adapted from the nvidia/LocateAnything Space."""
import re
import time

from PIL import Image, ImageDraw, ImageFont

MODEL_ID = "nvidia/LocateAnything-3B"
COLORS = [(8, 145, 178), (220, 38, 38), (22, 163, 74), (37, 99, 235), (217, 119, 6), (147, 51, 234)]


def build_prompt(task, query):
    cats = "</c>".join(c.strip() for c in query.split(",") if c.strip()) or "objects"
    if task == "OCR":
        return "Detect all the text in box format."
    if task == "Grounding":
        return f"Locate all the instances that match the following description: {cats}."
    if task == "GUI":
        return f"Locate the region that matches the following description: {cats}."
    if task == "Pointing":
        return f"Point to: {cats}."
    return f"Locate all the instances that matches the following description: {cats}."


def parse(text, default_label, width, height):
    """Turn <ref>label</ref><box><x1><y1><x2><y2></box> (0-1000 scale) into pixel detections."""
    found, label = [], None
    for m in re.finditer(r"<ref>(.*?)</ref>|<box>(.*?)</box>", text, re.I | re.S):
        if m.group(1) is not None:
            label = m.group(1).strip() or label
            continue
        nums = [float(n) for n in re.findall(r"<\s*(\d+(?:\.\d+)?)\s*>", m.group(2))]
        if len(nums) not in (2, 4):
            continue
        px = [round(max(0, min(1000, n)) * (width if i % 2 == 0 else height) / 1000, 1)
              for i, n in enumerate(nums)]
        if len(px) == 4:
            px = [min(px[0], px[2]), min(px[1], px[3]), max(px[0], px[2]), max(px[1], px[3])]
        found.append({"type": "box" if len(px) == 4 else "point",
                      "label": label or default_label, "coords": px})
    return found


def draw(image, detections):
    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    unit = max(1, round(min(base.size) / 400))
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 9 * unit)
    except OSError:
        font = ImageFont.load_default(9 * unit)
    for det in detections:
        color = COLORS[sum(map(ord, det["label"])) % len(COLORS)]
        c = det["coords"]
        if det["type"] == "box":
            d.rectangle(c, fill=color + (50,), outline=color, width=2 * unit)
            x, y = c[0], c[1]
        else:
            r = 5 * unit
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=color, outline="white", width=unit)
            x, y = c[0] + r, c[1]
        left, top, right, bottom = d.textbbox((0, 0), det["label"], font=font)
        tw, th = right - left + 4 * unit, bottom - top + 4 * unit
        ty = y - th if y - th >= 0 else y
        d.rectangle([x, ty, x + tw, ty + th], fill=color)
        d.text((x + 2 * unit - left, ty + 2 * unit - top), det["label"], fill="white", font=font)
    return Image.alpha_composite(base, overlay).convert("RGB")


class Worker:
    def __init__(self, model_path=MODEL_ID):
        import torch
        from transformers import AutoModel, AutoProcessor, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("No NVIDIA GPU with CUDA was found by PyTorch.")
        self.torch = torch
        self.dtype = torch.bfloat16
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(
            model_path, torch_dtype=self.dtype, _attn_implementation="sdpa",
            trust_remote_code=True).to("cuda").eval()

    def generate(self, image, prompt, mode, short_side):
        # Shrink large images; boxes are normalised, so they still map onto the original.
        if min(image.size) > short_side:
            s = short_side / min(image.size)
            image = image.resize((round(image.width * s), round(image.height * s)), Image.BILINEAR)
        messages = [{"role": "user", "content": [
            {"type": "image", "image": image}, {"type": "text", "text": prompt}]}]
        text = self.processor.py_apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        images, videos = self.processor.process_vision_info(messages)
        inputs = self.processor(text=[text], images=images, videos=videos, return_tensors="pt").to("cuda")
        with self.torch.no_grad():
            result = self.model.generate(
                pixel_values=inputs["pixel_values"].to(self.dtype),
                input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"],
                image_grid_hws=inputs.get("image_grid_hws"), tokenizer=self.tokenizer,
                max_new_tokens=8192, use_cache=True, generation_mode=mode,
                temperature=0.7, do_sample=True, top_p=0.9, top_k=20,
                repetition_penalty=1.1, verbose=True)
        self.torch.cuda.empty_cache()
        return result[0] if isinstance(result, tuple) else result


class MockWorker:
    """Fake model for trying the interface without a GPU. Draws one made-up box."""

    def generate(self, image, prompt, mode, short_side):
        time.sleep(0.2)
        return "<ref>MOCK result</ref><box><100><100><600><400></box>"
