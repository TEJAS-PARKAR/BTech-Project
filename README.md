# CAD-Based Mechanical Assembly Fit-Risk Prediction Using PointNet++

A deep learning and computational geometry system for predicting **fit-risk indicators** (interference, clearance, alignment, and overall fit-risk category) on two-component mechanical joints from CAD files and 3D point clouds.

---

## Key Capabilities

1. **Dual CAD Input Workflows (`cad/`)**:
   - **Workflow A (Single Assembled CAD)**: Loads a single CAD/mesh file (`STEP`, `STP`, `IGES`, `IGS`, `STL`, `OBJ`, `PLY`, `3MF`, `GLB`, `GLTF`) containing two assembled components, separates them, and preserves their relative positions.
   - **Workflow B (Two Separate CAD Files)**: Loads Part A and Part B separately and applies an explicit user-supplied relative translation and rotation (or assembly metadata). Experimental centroid auto-fit is available only as an optional suggestion and never used silently.
2. **Common Scale-Preserving 7D Point-Cloud Representation**:
   - `(x, y, z, nx, ny, nz, part_id)` in millimeters, sampled separately per component (`2048` points per part by default -> `4096` points total).
   - Preserves physical dimensions across assemblies (no per-sample unit-sphere normalization).
3. **CAD-Driven Synthetic Shaft-in-Hole Generator (`data/cad_synthetic_generator.py`)**:
   - Parametric cylindrical shaft + cylindrical hole housing meshes with controlled variations in shaft diameter, hole diameter, lateral offset, angular misalignment, engagement depth, coordinate noise, dropout, and partial visibility.
4. **Geometric Ground-Truth Labels (`data/geometric_labels.py`)**:
   - Computes exact diametral clearance $C = D_{\text{hole}} - D_{\text{shaft}}$, geometric penetration, minimum surface separation, axis displacement, and angular deviation using configurable physical thresholds.
   - Distinguishes geometric fit-risk scores from calibrated physical failure probabilities.
5. **PointNet++ + Assembly Relationship Architecture (`models/`)**:
   - `PointNet2Backbone` (Multi-Scale Grouping Set Abstraction) + `PartEmbedding` + `AssemblyRelationModule` (Cross-Part Attention & `InterfaceExtractor`) + `RiskPredictionHead`.
   - Retains `PointNetBackbone` (with T-Nets) for architectural comparison.
6. **Leakage-Free Training, Evaluation & Baselines (`training/`, `experiments/`)**:
   - Splits by `design_id` so test samples contain unseen base CAD geometries.
   - Handles class imbalance via inverse-frequency class weights and `WeightedRandomSampler`.
   - Benchmarks Traditional Geometric Calculation vs. PointNet++ (without Relation Module) vs. PointNet++ (with Relation Module).

---

## Project Structure

```
btechproject/
├── cad/
│   ├── cad_loader.py               # Workflow A & B CAD loading (STEP/IGES/STL/OBJ)
│   └── point_sampler.py            # Scale-preserving 7D point cloud sampling
├── data/
│   ├── cad_synthetic_generator.py  # Parametric shaft-in-hole CAD dataset generator
│   ├── geometric_labels.py         # Exact geometric measurements & configurable risk labels
│   ├── dataset.py                  # Leakage-free PyTorch Dataset & balanced DataLoaders
│   └── dataset_generator.py        # Legacy analytical generator (preserved)
├── models/
│   ├── pointnet2_utils.py          # PointNet++ FPS, Ball Query, SetAbstractionMSG
│   ├── pointnet_utils.py           # Canonical PointNet T-Net & regularizer
│   ├── backbone.py                 # PointNet2Backbone & PointNetBackbone
│   ├── assembly_relation.py        # Cross-part attention & interface extraction
│   ├── risk_predictor.py           # Multi-task head & class-weighted loss
│   └── predictor_pipeline.py       # Unified CAD-to-risk inference & direct geometry
├── training/
│   ├── config.yaml                 # Hyperparameters & physical scaling settings
│   ├── train.py                    # Reproducible training with early stopping
│   └── evaluate.py                 # Accuracy, BalAcc, Macro-F1, MAE/RMSE & robustness
├── experiments/
│   └── benchmark_comparison.py     # Geometric baseline vs PointNet++ ablations
├── visualizer/
│   ├── app.py                      # Streamlit 3D dashboard (Workflow A, B, .npy, synthetic)
│   └── plot_utils.py               # Plotly 3D & gauge utilities
├── tests/
│   └── test_cad_pipeline.py        # Automated pytest suite
└── test_pipeline.py                # End-to-end model smoke test
```

---

## Quickstart

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Run automated tests
pytest tests/test_cad_pipeline.py -v

# 3. Generate synthetic CAD dataset (e.g., 10,000 samples)
python data/cad_synthetic_generator.py --num_samples 10000 --points_per_part 2048 --save_dir data/cad_samples

# 4. Train PointNet++ model
python training/train.py --config training/config.yaml

# 5. Evaluate on unseen test designs
python training/evaluate.py --checkpoint checkpoints/best_model.pth --data_dir data/cad_samples

# 6. Run baseline comparison (Geometric vs PointNet++ w/o Relation vs PointNet++ w/ Relation)
python experiments/benchmark_comparison.py

# 7. Launch interactive dashboard
streamlit run visualizer/app.py
```
