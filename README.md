# Face Sketch → Photo Search

Find a person from a hand-drawn sketch. Real face photos are indexed with the stock **buffalo_s** embedder, and sketches are queried with a **fine-tuned embedder** that maps sketches into the same space. Everything runs on **OpenVINO** (CPU).

> Proof of concept. The sketch embedder is buffalo_s with a **PDT (Prepended Domain Transformer) block** added in front, trained on a small public dataset and tested on a partial one. The output is a shortlist for human review, not an identification.

---

## Results

Sketch → photo verification, tested on partially available CUFSF (N = 180 pairs).

### Accuracy

| Model | Rank-1 | Rank-10 | TAR @ FAR=0.001 |
|---|:---:|:---:|:---:|
| buffalo_s (baseline) | 0.792 ± TODO | 0.861 ± TODO | 0.604 ± TODO |
| **+ PDT block, OpenVINO FP32** | **0.832** ± 0.037 | **0.891** ± 0.031 | 0.653 ± 0.047 |
| + PDT block, OpenVINO INT8 | 0.812 ± 0.039 | 0.881 ± 0.032 | **0.703** ± 0.045 |

± is the standard error, sqrt(p(1−p)/N), with N = 180.

### Speed (1000 iterations)

Measured on a laptop CPU: **Intel Core i5-1135G7** @ 2.40 GHz (11th gen, 4 cores / 8 threads), no GPU.

| Model | Median latency | Throughput |
|---|:---:|:---:|
| OpenVINO FP32 | 17.83 ms | 204.5 FPS |
| OpenVINO INT8 | **10.88 ms** | **331.1 FPS** |

INT8 is about **1.6× faster** than FP32.

---

## Findings

- **The PDT block improves sketch matching.** Over the buffalo_s baseline, FP32 gains about +4.0 points at rank-1, +3.0 at rank-10 and +4.9 on TAR@FAR=0.001.
- **A plain output-side linear projection did not beat the PDT block.** On the FS2K validation split both reached about the same rank-1 (~0.49 vs a 0.405 baseline), so I kept the PDT block, which also works on the input side and can be quantized with the rest of the model.
- **INT8 keeps most of the accuracy.** It runs about 1.6× faster. Rank-1 and rank-10 drop by about 2 and 1 points. TAR@FAR=0.001 comes out higher than FP32 (0.703 vs 0.653), but that difference is inside the reported ±, so I wouldn't read it as a real gain.
- **The gains are modest and the test set is small.** With N = 180, the rank-1 and rank-10 improvements are about the size of the ± ranges. Treat them as a promising signal, not a conclusion.
- **FS2K has identity overlap.** The same people appear in the official train and test splits (with different sketches), so validation numbers on FS2K are optimistic. The CUFSF test set is the more trustworthy number.

## The sketch embedder: PDT block

The model is defined in [`face_reader/models/iresnet100_with_pdt.py`](face_reader/models/iresnet100_with_pdt.py) (TODO: check that this file matches the buffalo_s MobileFaceNet backbone actually used). It follows the idea from
[*Prepended Domain Transformer: Heterogeneous Face Recognition without Bells and Whistles*](https://arxiv.org/abs/2210.06529)
(George, Mohammadi, Marcel). The paper adds a small block **in front of** a pretrained face recognition network, so the network itself stays untouched. The block learns to turn images from another domain (sketch, thermal, near-infrared) into something the original network already understands, and it needs only a small set of paired samples to train.

```
sketch ──► x + PDT(x) ──► frozen face recognition backbone ──► 512-d embedding
 3×H×W       3×H×W               (identity features)
          (trainable)
```

The block is residual: the PDT output is added to the input image. Its last conv is zero-initialized, so training starts exactly at the buffalo_s baseline and only learns a correction.

What is in the file:

| Part | What it does |
|---|---|
| `PDTBlock` | Four parallel branches on the input: a 1×1 conv, a 3×3 average pool + 1×1 conv, a 1×1 → 5×5 conv, and a 1×1 → 3×3 → 3×3 conv. Their outputs are concatenated, re-weighted by CBAM attention (`ChannelAttentionLayer` and `SpatialAttentionLayer`), and projected by a linear 1×1 conv back to 3 channels, so the output has the same shape as the input image. |
| `IResNet`, `iresnet100()`, `iresnet50()` | Backbone architectures, written the same way as insightface's `arcface_torch`. A `backbone.pth` loads directly through the `weights` argument. |
| `SketchPDTModel` | The full model: it freezes the backbone, puts a `PDTBlock` in front, and keeps BatchNorm in eval mode during training. Gradients flow through the frozen backbone and update only the PDT block. |

With the default `ch=4`, the PDT block has **1,041 parameters**, so training changes very little compared with the millions in the backbone.

```python
from face_reader.models.iresnet100_with_pdt import SketchPDTModel, iresnet100

model = SketchPDTModel(iresnet100("backbone.pth"))
```

The photos in the index still go through the unmodified buffalo_s embedder, and only the sketch side gets the PDT block. Both embeddings stay in one space, so they can be compared with cosine similarity.

### Reading the results

- **Why it helps:** the backbone already separates identities well on photos. A sketch looks different, and the PDT block only has to adapt the input so the sketch looks more like a photo to the backbone. That is a much easier job than retraining the whole network on a small sketch dataset.
- **Why it beats a single linear layer:** a single linear projection can only apply one fixed mix of colour channels per pixel. The PDT block looks at several neighbourhood sizes and uses attention, so it can change local structure, not just colour.
- **Why quantization works:** the block is small and made of ordinary convolutions, so INT8 keeps most of the accuracy (rank-1 0.812 vs 0.832) and cuts latency from 17.8 ms to 10.9 ms.
- **How far to trust it:** the test set is small (N = 180) and the rank-1 and rank-10 gains are about the size of the ± ranges, so this is a promising signal and not a final result.

---

## Training

Only the PDT block is trained. The backbone is frozen and its BatchNorm layers stay in eval mode, so gradients flow through the backbone but only the ~1K PDT parameters update.

| Setting | Value |
|---|---|
| Backbone | buffalo_s `w600k_mbf.onnx` (MobileFaceNet, 512-d), frozen |
| Trainable | PDT block only (1,041 params, `ch=4`) |
| Loss | InfoNCE (sketch→photo, in-batch negatives), temperature `TODO`, margin `TODO` |
| Optimizer | `TODO` (Adam / AdamW) |
| Learning rate | 1e-4 |
| Weight decay | 0.0 |
| Batch size | `TODO` |
| Epochs / early stopping | `TODO` max epochs, patience `TODO`, best checkpoint by validation rank-1 |
| Data | FS2K train (+ `TODO`: say whether CUFS was also used for training) |
| Input | sketch converted to 3-channel grayscale, normalized as `(x − 127.5) / 127.5` |
| Photo side | frozen backbone, no gradient |

**Loss.** For a batch of B sketch/photo pairs, each sketch embedding is scored against all B photo embeddings. The matching photo is the positive and the other B−1 are negatives. The logits are cosine similarities divided by the temperature, followed by cross-entropy. `TODO`: say whether the loss is symmetric (photo→sketch too) and where the margin is applied.

**Validation.** Rank-1, rank-10 and TAR@FAR are computed on the validation split with the eval transforms and the model in eval mode.

---

## Data

| | Dataset |
|---|---|
| Training | [FS2K](https://github.com/DengPingFan/FS2K) |
| Testing | [CUFSF](https://mmlab.ie.cuhk.edu.hk/archive/cufsf/) (only the publicly available part, N = 180 pairs) |

Method: [Prepended Domain Transformer (arXiv:2210.06529)](https://arxiv.org/abs/2210.06529).

---

## How it works

```
register   photo  → SCRFD detect → 5-point align → buffalo_s embedder ─┐
                                                                       ├→ FAISS index (cosine)
recognize  sketch → SCRFD detect → 5-point align → sketch embedder ────┘
```

The two embedders share one embedding space, so a sketch embedding can be searched directly against the photo index.

## Project layout

```
main.py                     entry point
face_reader/
  config.py                 shared settings (.env, READER_* variables, CLI flags)
  cli.py                    register / recognize commands
  pipeline.py               load models, detect and align faces
  index.py                  FAISS index with names
  sources.py                camera, video, image and folder input
  models/detector.py        SCRFD on OpenVINO
  models/embedder.py        embedder on OpenVINO
  models/iresnet100_with_pdt.py   PDT block + backbone, used for training the sketch model
  tasks/register.py         build the index from photos
  tasks/recognize.py        search the index
```

## Usage

Set the models in `.env` (any setting can also be passed as a flag):

```
READER_DET_MODEL=models/det_500m.onnx
READER_EMBED_MODEL=models/w600k_mbf.onnx          # buffalo_s, builds the index
READER_QUERY_EMBED_MODEL=models/sketch_embed.xml  # sketch model, used to search
```

Build the index from photos (name = file name):

```
python main.py register --folder photos
```

Or from a camera (SPACE to save a face, ESC to finish):

```
python main.py register --name alice
```

Search with a sketch:

```
python main.py recognize --source sketch.png --top-k 3
```

Useful flags: `--match-threshold`, `--det-thresh`, `--device`, `--index-dir`, `--overwrite`.

Scores are cosine similarities. Sketch scores are lower and noisier than photo-to-photo scores, so use the top-k list for human review rather than a hard threshold.

## Requirements

`openvino`, `insightface`, `onnxruntime`, `faiss-cpu`, `opencv-python`, `pydantic-settings`