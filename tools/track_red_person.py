#!/usr/bin/env python3
"""Track one visually specified person in a video and export transparent PNG cutouts.

Designed for the supplied clip: the target is the person in a red one-piece swimsuit,
standing on the RIGHT in the early frames. The default anchor is source frame 10
(0-based), before the target moves much. Review the first-frame detection before trusting
the full sequence. This script does not infer unseen views.
"""
import argparse
import os
from pathlib import Path

import cv2
import numpy as np
import supervision as sv
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
from sam2.build_sam import build_sam2_video_predictor, build_sam2
from sam2.sam2_image_predictor import SAM2ImagePredictor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="Input MP4")
    ap.add_argument("--prompt", default="woman wearing a red one-piece swimsuit")
    ap.add_argument("--anchor-frame", type=int, default=10, help="0-based source frame used to initialise tracking")
    ap.add_argument("--box-threshold", type=float, default=0.35)
    ap.add_argument("--text-threshold", type=float, default=0.25)
    ap.add_argument("--allow-left-detections", action="store_true",
                    help="Disable the default right-half filter if the target is elsewhere")
    ap.add_argument("--output", default="red_person_output")
    ap.add_argument("--sam-checkpoint", default="checkpoints/sam2.1_hiera_base_plus.pt")
    ap.add_argument("--sam-config", default="configs/sam2.1/sam2.1_hiera_b+.yaml")
    args = ap.parse_args()

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPU required by this demo. Run in a GPU-enabled Colab runtime.")
    # T4 (compute capability 7.5) does not support BF16; use FP16 there.
    major, minor = torch.cuda.get_device_capability(0)
    amp_dtype = torch.bfloat16 if major >= 8 else torch.float16
    torch.autocast(device_type="cuda", dtype=amp_dtype).__enter__()
    if major >= 8:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    out = Path(args.output)
    frames_dir, cutouts_dir, overlays_dir = out / "frames", out / "cutouts", out / "overlays"
    for d in (frames_dir, cutouts_dir, overlays_dir):
        d.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video: {args.video}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    if args.anchor_frame < 0 or args.anchor_frame >= total:
        raise SystemExit(f"anchor-frame must be between 0 and {total-1}")

    # SAM2 video predictor consumes ordered JPEG frames. Start at the chosen anchor
    # so that its initial detection is the person in red rather than the foreground person.
    cap.set(cv2.CAP_PROP_POS_FRAMES, args.anchor_frame)
    source_indices = []
    idx = args.anchor_frame
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        name = f"{idx:06d}.jpg"
        cv2.imwrite(str(frames_dir / name), frame)
        source_indices.append(idx)
        idx += 1
    cap.release()
    if not source_indices:
        raise SystemExit("No frames extracted.")

    sam_video = build_sam2_video_predictor(args.sam_config, args.sam_checkpoint)
    sam_image = build_sam2(args.sam_config, args.sam_checkpoint)
    image_predictor = SAM2ImagePredictor(sam_image)
    processor = AutoProcessor.from_pretrained("IDEA-Research/grounding-dino-tiny")
    detector = AutoModelForZeroShotObjectDetection.from_pretrained(
        "IDEA-Research/grounding-dino-tiny"
    ).to("cuda")

    first_path = frames_dir / f"{source_indices[0]:06d}.jpg"
    first_bgr = cv2.imread(str(first_path))
    first_rgb = cv2.cvtColor(first_bgr, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(first_rgb)
    inputs = processor(images=pil, text=args.prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        outputs = detector(**inputs)
    detections = processor.post_process_grounded_object_detection(
        outputs, inputs.input_ids, threshold=args.box_threshold,
        text_threshold=args.text_threshold, target_sizes=[pil.size[::-1]]
    )[0]
    boxes = detections["boxes"].detach().cpu().numpy()
    scores = detections["scores"].detach().cpu().numpy()
    labels = detections["labels"]

    # In the supplied source the target is to the right of the foreground person.
    candidates = []
    for box, score, label in zip(boxes, scores, labels):
        cx = (float(box[0]) + float(box[2])) / 2
        if args.allow_left_detections or cx >= width * 0.50:
            candidates.append((float(score), box, str(label)))
    if not candidates:
        raise SystemExit(
            "No right-side target detection. Try --prompt 'person in red swimsuit' "
            "or disable right-half filtering in the script."
        )
    candidates.sort(key=lambda x: x[0], reverse=True)
    score, box, label = candidates[0]
    print(f"Initial target: {label}, confidence={score:.3f}, box={box.tolist()}")
    image_predictor.set_image(first_rgb)
    masks, _, _ = image_predictor.predict(
        point_coords=None, point_labels=None, box=box[None, :], multimask_output=False
    )
    mask = masks[0]
    if mask.ndim == 3:
        mask = mask[0]
    mask = mask.astype(bool)

    state = sam_video.init_state(video_path=str(frames_dir))
    _, obj_ids, _ = sam_video.add_new_mask(
        inference_state=state, frame_idx=0, obj_id=1, mask=mask
    )

    # Propagate the selected person's mask through all remaining frames.
    for local_idx, out_obj_ids, out_logits in tqdm(
        sam_video.propagate_in_video(state), total=len(source_indices), desc="Tracking"
    ):
        if 1 not in list(out_obj_ids):
            continue
        oi = list(out_obj_ids).index(1)
        m = (out_logits[oi] > 0).detach().cpu().numpy().squeeze().astype(bool)
        src_idx = source_indices[local_idx]
        frame_path = frames_dir / f"{src_idx:06d}.jpg"
        bgr = cv2.imread(str(frame_path))
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        rgba = np.dstack([rgb, (m.astype(np.uint8) * 255)])
        Image.fromarray(rgba).save(cutouts_dir / f"target_{src_idx:06d}.png")
        overlay = rgb.copy()
        tint = np.zeros_like(rgb)
        tint[:, :, 1] = 255
        overlay[m] = (0.55 * overlay[m] + 0.45 * tint[m]).astype(np.uint8)
        cv2.imwrite(str(overlays_dir / f"overlay_{src_idx:06d}.jpg"),
                    cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

    (out / "README.txt").write_text(
        "Tracked cutouts are AI segmentation estimates, not ground-truth masks.\n"
        f"Input: {args.video}\nPrompt: {args.prompt}\nAnchor source frame: {args.anchor_frame}\n"
        "Inspect overlays for mask drift/occlusion before using cutouts for reference views.\n"
        "No back view is measured by this extraction. Any back view must be labelled generated.\n"
    )
    print(f"Done. Transparent PNGs: {cutouts_dir}; inspect overlays: {overlays_dir}")


if __name__ == "__main__":
    main()
