import io
import numpy as np
import torch
from PIL import Image
from transformers import Sam3Processor, Sam3Model

# ---------------------------------------------------------------------
# Model initialization (global, loaded once)
# ---------------------------------------------------------------------
MODEL_ID = "facebook/sam3"
device = "cuda" if torch.cuda.is_available() else "cpu"

model = Sam3Model.from_pretrained(
    MODEL_ID,
    local_files_only=True,
    torch_dtype=torch.float32,
).to(device)
model.eval()

processor = Sam3Processor.from_pretrained(
    MODEL_ID,
    local_files_only=True,
)

# ---------------------------------------------------------------------
# Inference function (called by Flask)
# ---------------------------------------------------------------------
def predict(
    files,
    prompts=None,
    score_threshold=0.3,
    mask_threshold=0.0,
    **kwargs,
):
    """
    Run SAM3 instance segmentation for ONE image and MULTIPLE prompts.

    IMPORTANT:
    - SAM3 does NOT support multiple prompts in a single forward pass.
    - We therefore loop over prompts and aggregate results.
    """

    # ------------------------------------------------------------
    # 1. Validate input
    # ------------------------------------------------------------
    if "image" not in files:
        return {"status_code": 400, "message": "No image provided"}

    # Normalize prompts → List[str]
    if prompts is None:
        prompt_list = ["object"]
    elif isinstance(prompts, list):
        prompt_list = [str(p) for p in prompts]
    else:
        prompt_list = [str(prompts)]

    # ------------------------------------------------------------
    # 2. Load image (.npy sent via Flask)
    # ------------------------------------------------------------
    try:
        raw_npy = np.load(io.BytesIO(files["image"].read()))
    except Exception as e:
        return {
            "status_code": 500,
            "message": f"Failed to load image npy: {e}",
        }

    image_pil = Image.fromarray(raw_npy).convert("RGB")

    # ------------------------------------------------------------
    # 3. Run SAM3 ONCE PER PROMPT
    # ------------------------------------------------------------
    all_masks = []
    all_boxes = []
    all_scores = []
    all_labels = []

    for prompt_idx, prompt in enumerate(prompt_list):
        try:
            inputs = processor(
                images=image_pil,
                text=prompt,               # 🔑 SINGLE PROMPT ONLY
                return_tensors="pt",
            ).to(device)
        except Exception as e:
            return {
                "status_code": 500,
                "message": f"Tokenizer error for prompt '{prompt}': {e}",
            }

        with torch.no_grad():
            outputs = model(**inputs)

        processed = processor.post_process_instance_segmentation(
            outputs,
            threshold=score_threshold,
            mask_threshold=mask_threshold,
            target_sizes=inputs["original_sizes"].tolist(),
        )[0]

        # No detections for this prompt
        if len(processed["scores"]) == 0:
            continue

        all_masks.append(processed["masks"])
        all_boxes.append(processed["boxes"])
        all_scores.append(processed["scores"])
        all_labels.append(
            torch.full(
                (len(processed["scores"]),),
                prompt_idx,
                dtype=torch.long,
                device=processed["scores"].device,
            )
        )

    # ------------------------------------------------------------
    # 4. Aggregate results
    # ------------------------------------------------------------
    if len(all_scores) == 0:
        masks = torch.empty((0,), device=device)
        boxes = torch.empty((0, 4), device=device)
        scores = torch.empty((0,), device=device)
        labels = torch.empty((0,), dtype=torch.long, device=device)
    else:
        masks = torch.cat(all_masks, dim=0)
        boxes = torch.cat(all_boxes, dim=0)
        scores = torch.cat(all_scores, dim=0)
        labels = torch.cat(all_labels, dim=0)

    # ------------------------------------------------------------
    # 5. Return files to Flask ZIP handler
    # ------------------------------------------------------------
    file_dict = {
        "masks.npy": (np.save, masks.cpu().numpy().astype(bool)),
        "bboxes.npy": (np.save, boxes.cpu().numpy().astype(float)),
        "scores.npy": (np.save, scores.cpu().numpy().astype(float)),
        "labels.npy": (np.save, labels.cpu().numpy().astype(int)),
    }

    return {
        "status_code": 200,
        "file_dict": file_dict,
    }

