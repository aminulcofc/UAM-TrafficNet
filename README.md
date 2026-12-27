# F-VAPL | UAV vehicle detection and traffic state estimation

**Factorized Visibility-Aware Probabilistic Localization** extends YOLO11s to estimate where a vehicle is, how uncertain its location is, and how much a trajectory model should trust the observation.

Research companion to *A Hybrid Deep Learning and Probabilistic Artificial Intelligence Framework for UAV-Based Vehicle Detection and Traffic State Estimation*.

[Method](#method) · [Datasets](#datasets) · [Environment](#environment) · [Reproduction workflow](#reproduction-workflow) · [Results](#results) · [Limitations](#limitations) · [Citation](#citation)

## Highlights

On the eight-class VisDrone2019-DET benchmark, F-VAPL improves mAP50 from **40.9% to 44.5%** and mAP50–95 from **21.1% to 24.0%**. The additional computation increases reported latency from 14.8 to 18.2 ms per image.

At 20% connected-vehicle (CV) penetration, the pooled CitySim–NGSIM experiment reports **5.1 m queue-length error** and **6.5 s travel-delay error**, down from 10.5 m and 12.8 s with baseline vehicle trajectory reconstruction (VTR).

> All results below come from the manuscript. This guide describes its experimental protocol. The environment check verifies the core software stack only. Reproducing F-VAPL requires the custom detection heads, calibration model, and VTR implementation.

## Method

A vehicle hidden behind a bus and a vehicle cut off by the image border can both be difficult to localize. In the first case, part of the vehicle is hidden within the image. In the second, part lies outside the camera view. F-VAPL uses both labels so that a vehicle can experience both conditions simultaneously.

```mermaid
flowchart TD
    A[UAV image] --> B[YOLO11s features and candidate boxes]
    B --> C[Candidate features and distances to image edges]
    C --> D[Six visibility probabilities]
    C --> E[Six box means and full covariances]
    D --> F[Gaussian mixture]
    E --> F
    B --> G[Logistic reliability calibration]
    F --> G
    F --> H[Road-plane projection]
    G --> I[Camera occupancy and reliability]
    H --> I
    I --> J[Trajectory reconstruction]
    K[Connected-vehicle observations] --> J
    J --> L[Trajectories, queues and delays]
```

### 1. Encode visibility

The manuscript assigns a one-based state ID using $s = 3T + O + 1$, where $T$ indicates truncation and $O$ denotes occlusion severity.

| State | T | O | Interpretation |
|---:|---:|---:|---|
| 1 | 0 | 0 | Fully visible |
| 2 | 0 | 1 | Partially occluded |
| 3 | 0 | 2 | Heavily occluded |
| 4 | 1 | 0 | Truncated only |
| 5 | 1 | 1 | Truncated and partially occluded |
| 6 | 1 | 2 | Truncated and heavily occluded |

For example, a truncated vehicle with partial occlusion belongs to state 5. A zero-based classification target would use index 4. Keep the indexing convention consistent across training, evaluation, and plots.

### 2. Measure image-boundary geometry

Undo resizing and letterboxing before computing the descriptor from each decoded candidate, before probabilistic refinement. For image width $W$, height $H$, and candidate edges $x_l,y_t,x_r,y_b$, the four distances are

$$
d = (x_l/W,\; y_t/H,\; (W-x_r)/W,\; (H-y_b)/H).
$$

Negative values identify an edge beyond the frame. Clipping a box too early removes this information. A small distance alone does not establish truncation.

### 3. Estimate a distribution over boxes

The detector models normalized center coordinates and logarithmic box dimensions.

$$
z = (x_c/W,\; y_c/H,\; \ln(w/W),\; \ln(h/H)).
$$

The visibility head predicts six weights $q_s$. Each state has a learned mean $\mu_s$ and a full covariance matrix $\Sigma_s$.

$$
p(z) = \sum_{s=1}^{6} q_s\,\mathcal{N}(z;\mu_s,\Sigma_s).
$$

Each component contributes four mean offsets and ten lower-triangular Cholesky parameters. With six visibility logits, this adds **90 outputs per candidate**. The minimum Cholesky diagonal offset is 0.001 and the covariance regularizer is 0.0001.

The mixture mean and total covariance summarize uncertainty for downstream use.

$$
\bar{\mu}=\sum_s q_s\mu_s,\qquad
\Sigma_{\mathrm{total}}=\sum_s q_s\left[\Sigma_s+(\mu_s-\bar{\mu})(\mu_s-\bar{\mu})^\top\right].
$$

The second term captures disagreement between possible box locations. Even individually precise components can produce a wide overall distribution when they disagree.

### 4. Calibrate detection reliability

A regularized logistic model combines the maximum vehicle-class probability, total covariance information, visibility entropy, and boundary geometry. Its target is a correct class and a one-to-one match at intersection over union (IoU) of at least 0.50. Duplicates and unmatched detections count as incorrect.

Use the resulting score for ranking and filtering. Keep matching and non-maximum suppression consistent when comparing calibrators.

### 5. Reconstruct trajectories

Project each mean to road coordinates using a calibrated mapping $g$. Propagate uncertainty with the local Jacobian $J$ and add mapping covariance.

$$
m=g(\bar{\mu}),\qquad C\approx J\Sigma_{\mathrm{total}}J^\top+C_{\mathrm{map}}.
$$

The projected distribution spreads camera occupancy across nearby cells. Calibrated reliability weights each contribution. Verified CV reports occupy a separate binary channel. Adding log reliability to attention scores reduces the influence of uncertain camera observations while preserving verified reports.

## Datasets

| Dataset | Role | Evaluation protocol |
|---|---|---|
| VisDrone2019-DET | Detector training, calibration, and testing | Eight vehicle classes with original visibility attributes |
| UAVDT | Cross-dataset generalization | Report direct transfer and fine-tuning separately |
| CitySim, Intersection A | Traffic reconstruction | Run VisDrone-trained detectors on synchronized drone imagery |
| NGSIM, Peachtree Street | Traffic reconstruction | Use calibrated camera-plane projections matched to VisDrone visibility strata |

### VisDrone split

| Partition | Images | Purpose |
|---|---:|---|
| Training | 6,471 | Optimize model weights |
| Validation — development | 384 | Select models and tune hyperparameters |
| Validation — calibration | 164 | Fit the final logistic calibrator |
| Test-dev | 1,610 | Final evaluation |
| **Total** | **8,629** | |

The two validation subsets form the original 548-image validation set. Split at image level and retain the image IDs. Matching the counts alone cannot guarantee the same partition.

**Retained classes** include bicycle, car, van, truck, tricycle, awning-tricycle, bus, and motor. Exclude ignored and non-vehicle targets from positive examples. Preserve the original box coordinates, validity flags, class IDs, truncation, and occlusion. A standard five-column YOLO label file alone loses the two visibility attributes.

## Environment

The paper reports Windows 11 (64-bit), Python 3.11, PyTorch 2.6.0, CUDA 12.4, and Ultralytics 8.4.216. The benchmark workstation used an Intel Core i7-13700H, 16 GB RAM, and an NVIDIA GeForce RTX 4060 Laptop GPU with 8 GB GDDR6.

### Core setup on Windows

Run these PowerShell commands from the project root to create an isolated environment. The commands use the virtual environment directly so activation is optional.

```powershell
py -3.11 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install --upgrade pip
& $python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
& $python -m pip install ultralytics==8.4.216
& $python -m pip check
& $python -c "import torch, ultralytics; print('PyTorch', torch.__version__, 'Ultralytics', ultralytics.__version__); print('CUDA', torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU only')"
```

The torchvision pin is a suggested companion dependency. The other core versions follow the manuscript. If the check prints `CPU only`, GPU timing comparisons will be invalid. Additional dependencies depend on the implementation.

## Reproduction workflow

### Detector training

1. **Audit the annotations.** Verify the image counts, class mapping, visibility values, and positive box dimensions. Check that development and calibration image IDs do not overlap.
2. **Train YOLO11s.** Use the matched augmentation settings below. Save the selected checkpoint and development metrics.
3. **Initialize F-VAPL.** Load the converged backbone, neck, classification branch, and box branch. Randomly initialize the visibility, residual mean, and covariance heads.
4. **Optimize jointly.** Use YOLO's positive assignments. Combine the baseline detection loss with visibility cross-entropy, mixture negative log-likelihood (NLL), and the NLL of the component corresponding to the annotated state.
5. **Fit calibration.** Freeze the selected detector and use only the 164 reserved images. Save the feature order, preprocessing, and fitted coefficients with the checkpoint.
6. **Evaluate.** Report test-dev detection and calibration metrics, then evaluate UAVDT transfer separately from fine-tuning.

| Detector setting | Value |
|---|---|
| Input | 1024 × 1024 pixels |
| Batch size | 8 |
| Training budget | Up to 200 epochs with patience of 40 epochs |
| Optimizer | AdamW with weight decay 0.0005 |
| Learning rates | Backbone 0.0001, heads 0.001 |
| Schedule | Five warm-up epochs followed by cosine annealing |
| Precision | CUDA automatic mixed precision |
| Augmentation | Horizontal and vertical flips, HSV color shifts |
| Excluded transforms | Mosaic, MixUp, random cropping |
| Seeds | 42, 123, 2026 |

The excluded transforms can change visibility without updating the labels. Apply the same restrictions to the baseline for a controlled comparison.

### Traffic reconstruction

1. Separate training, validation, and test sequences for each site.
2. Sample connected vehicles by trajectory identity at 5%, 10%, 15%, and 20% penetration. Reuse identical observation masks for competing methods at each seed.
3. Align observations by timestamp and road coordinates. Use a consistent physical vehicle anchor across sources.
4. Compare binary camera occupancy with probabilistic occupancy and reliability-aware attention. Keep the CV channel separate.
5. Evaluate matched vehicle positions, lane queues, and trip delays. Preserve site-level outputs before pooling.

| VTR setting | Value |
|---|---|
| Road area | 120 × 80 m |
| Grid | 240 × 160 cells, each 0.5 × 0.5 m |
| Sampling | 5 Hz, or 0.2 s per frame |
| History and forecast | 15 frames in and 15 frames out, 3 s each |
| Patch | 4 × 4 cells, covering 2 × 2 m |
| Decoder | 8 autoregressive Transformer blocks, 8 heads, width 256 |
| Feed-forward width and dropout | 1,024 and 0.1 |
| Training | 100 epochs, batch size 16, AdamW |
| Learning rate and weight decay | 0.0001 each |
| Loss | Position MSE + 0.5 × velocity MSE |

## Results

### Detection and calibration

| Dataset and protocol | Model | mAP50 ↑ | mAP50–95 ↑ | ECE ↓ |
|---|---|---:|---:|---:|
| VisDrone, in-domain | YOLO11s | 40.9% | 21.1% | 15.27% |
| VisDrone, in-domain | F-VAPL | **44.5%** | **24.0%** | **1.28%** |
| UAVDT, transfer | YOLO11s | 36.8% | 18.7% | 13.4% |
| UAVDT, transfer | F-VAPL | **39.5%** | **20.8%** | **4.1%** |
| UAVDT, fine-tuned | YOLO11s | 43.2% | 23.4% | 9.6% |
| UAVDT, fine-tuned | F-VAPL | **46.1%** | **25.7%** | **2.9%** |

mAP50 averages class-wise AP at IoU 0.50. mAP50–95 averages over thresholds from 0.50 to 0.95 in steps of 0.05. Expected calibration error (ECE) measures the weighted gap between accuracy and confidence across 15 score bins.

### Visibility and calibration

For heavily occluded vehicles without truncation, AP50 rises from **6.3% to 11.2%**. The table below uses the broader groups in manuscript Table 6.

| Ground-truth group | YOLO11s AP50 | F-VAPL AP50 | Temperature scaling ECE | F-VAPL ECE |
|---|---:|---:|---:|---:|
| Fully visible | 44.9% | 46.5% | 9.6% | 2.63% |
| Occluded without truncation | 35.3% | 42.9% | 4.7% | 3.90% |
| All truncated vehicles, including joint cases | 19.4% | 27.6% | 17.4% | 5.24% |

Temperature scaling achieves slightly lower global ECE (1.20% versus 1.28%). F-VAPL has lower ECE in each listed visibility group. Opposing calibration errors can cancel when scores are pooled, and group ECE uses matched annotations.

### Detector ablation

| Configuration | mAP50–95 ↑ | ECE ↓ |
|---|---:|---:|
| A0 · YOLO11s | 21.1% | 15.27% |
| A1 · One Gaussian, diagonal covariance | 21.6% | 9.60% |
| A2 · One Gaussian, full covariance | 21.5% | 9.30% |
| A3 · Six Gaussians, full covariance | 22.1% | 8.90% |
| A4 · Add visibility branch | 23.1% | 8.40% |
| A5 · Add boundary descriptor | 23.8% | 11.44% |
| A6 · Temperature scaling on the extended detector | 23.8% | 10.15% |
| A7 · F-VAPL calibration | **24.0%** | **1.28%** |

The boundary descriptor improves AP while increasing ECE. The final calibration step accounts for much of the reduction in ECE. A6 uses the extended detector, whereas the 1.20% temperature-scaling result uses YOLO11s.

### Computational cost

| Model | Parameters | GFLOPs | Latency | Throughput |
|---|---:|---:|---:|---:|
| YOLO11s | 9.40 M | 55.0 | 14.8 ms | 67.6 FPS |
| F-VAPL | 10.15 M | 63.8 | 18.2 ms | 54.9 FPS |

These measurements cover detection at the reported resolution. They do not measure end-to-end traffic reconstruction latency.

### Pooled CitySim and NGSIM results

Each pair shows **baseline VTR → F-VAPL VTR**. Lower values are better.

| CV penetration | Trajectory MAE (m) | Queue error (m) | Delay error (s) |
|---:|---:|---:|---:|
| 5% | 3.85 → 2.95 | 18.5 → 12.1 | 22.4 → 15.2 |
| 10% | 3.10 → 2.35 | 14.2 → 8.6 | 17.1 → 10.4 |
| 15% | 2.65 → 1.90 | 11.8 → 6.2 | 14.5 → 7.8 |
| 20% | 2.40 → 1.65 | 10.5 → 5.1 | 12.8 → 6.5 |

At 20% penetration, relative error reductions are **31.3% for position, 51.4% for queue length, and 49.2% for delay**. For example, the queue error falls by 5.4 m, or 5.4 / 10.5 = 51.4%.

- **Trajectory MAE** averages Euclidean position errors for matched vehicle–time observations.
- **Queue length** measures the distance from the stop line to the farthest upstream queued vehicle in each lane. Vehicles moving at or below 1.5 m/s qualify. Empty queues have zero length.
- **Travel delay** measures excess travel time over free-flow travel at 13.9 m/s, with a minimum of zero.

## Limitations

- The eight-class VisDrone protocol excludes non-vehicle targets. Compare results only when class sets and evaluation rules match.
- NGSIM uses calibrated projections. The pooled traffic results combine two different observation protocols.
- Reliability estimates class-and-IoU correctness. Using it as an occupancy weight is an approximation. Nearby detections may remain dependent after duplicate suppression.
- First-order projection can lose information under strong perspective distortion or widely separated mixture components.
- The state-specific model leads the reported covariance variants on mAP50–95 and ECE. The shared-covariance variant achieves better overall NLL (−6.11 versus −5.75) and rare-state AP50 (7.2% versus 6.9%).

## Reproducibility checklist

For each run, retain the following artifacts so that comparisons can be audited.

- [ ] Git commit, package versions, device, and random seed
- [ ] Image and sequence split manifests, class mapping, and visibility counts
- [ ] Stage 1 and Stage 2 checkpoints, training logs, and loss weights
- [ ] Calibration coefficients, feature order, matching rules, and suppression settings
- [ ] Site mappings, registration covariance, timestamps, and CV identity masks
- [ ] Per-seed predictions, per-site errors, and aggregation scripts

## Citation

The following title-based entry identifies the manuscript. Use the published bibliographic record when available.

```bibtex
@misc{fvapl_uav_traffic,
  title = {A Hybrid Deep Learning and Probabilistic Artificial Intelligence
           Framework for {UAV}-Based Vehicle Detection and Traffic State Estimation},
  note = {Research manuscript describing {F-VAPL}}
}
```

## Data and licensing

Consult the original VisDrone2019-DET, UAVDT, CitySim, and NGSIM providers for access and redistribution terms. Cite the datasets used in your experiments. Check the licenses of the repository, model weights, and third-party dependencies separately before reuse.
