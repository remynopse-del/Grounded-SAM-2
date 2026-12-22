# Red-person reference extraction (Colab GPU)

This branch adds tools/track_red_person.py. It detects the person in the red one-piece swimsuit on the right side of the opening shot, then tracks the mask forward with SAM 2 and saves transparent PNG cutouts.

## Run in Google Colab
1. Open https://colab.research.google.com/ and choose Runtime > Change runtime type > T4 GPU or another available CUDA GPU. The script selects FP16 on older GPUs and BF16 on Ampere-or-newer GPUs..
2. Run:
```bash
!git clone -b feature/red-swimsuit-reference-extraction https://github.com/remynopse-del/Grounded-SAM-2.git
%cd Grounded-SAM-2
!pip install -e .
!pip install --no-build-isolation -e grounding_dino
!pip install transformers supervision opencv-python pillow tqdm
!mkdir -p checkpoints
!wget -q -O checkpoints/sam2.1_hiera_base_plus.pt https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt
```
3. Upload the original MP4:
```python
from google.colab import files
uploaded = files.upload()
video_name = next(iter(uploaded))
print(video_name)
```
4. Run:
```bash
!python tools/track_red_person.py --video "$video_name" --anchor-frame 10 --prompt "woman wearing a red one-piece swimsuit" --output red_person_output
```
5. Zip and download:
```python
!zip -qr red_person_output.zip red_person_output
from google.colab import files
files.download('red_person_output.zip')
```

## Why frame 10
The opening frames have lens flare and partial occlusion. Around source frame 10 (0-based), the target is more clearly visible on the right. The other person in the black/pink striped swimsuit is in the foreground/left. The script defaults to this anchor and filters detections to the right half.

## Output and quality checks
- cutouts/: transparent PNGs with the tracked person isolated.
- overlays/: visual checks showing the tracked mask on each source frame.
- frames/: frames from the anchor onward.
- Inspect overlays for mask drift, missing limbs, flare, and occlusion. If the first detection is wrong, discard the output and try a different prompt or anchor.
- The clip does not contain a clear, reliable back view. Any back-facing turnaround must be generated separately and labelled reconstructed.
- The tracker uses the lighter SAM 2.1 base-plus checkpoint by default. The separate vid2smplx fork requires Linux, an NVIDIA GPU (8 GB VRAM minimum in its README), model downloads, and SMPL-X/MANO registration. This script does not run vid2smplx.