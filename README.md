# BiGVR-DTA

![BiGVR-DTA architecture showing graph encoding, bidirectional cross-attention, residue weighting, sequence encoding, and affinity prediction](./model.png)

BiGVR-DTA predicts protein–ligand binding affinity from a protein pocket residue graph, a ligand atom graph, the protein sequence, and the ligand SMILES string. This repository provides the model implementation, metric definitions, and Linux environment record for peer review.

## Model overview

The protein and ligand graphs are encoded by separate three-layer GatedGCN encoders. After the third graph update, four-head cross-attention in each direction lets protein residues attend to ligand atoms and ligand atoms attend to protein residues. Feature-wise gates combine each node's cross-attention message with its intra-graph features.

The residue scoring head takes the fused residue features and their interaction gate vectors as input. Its sigmoid outputs weight the residue features in weighted mean pooling. The protein graph readout combines 0.3 times the weighted mean with 0.7 times the feature-wise maximum. The ligand graph uses feature-wise max pooling. Independent three-layer 1D CNNs encode the protein sequence and ligand SMILES. The graph and sequence representations are concatenated and passed to an MLP that predicts affinity.

The main experiments use the Smooth L1 affinity regression loss to train the residue scoring head end to end. The model configuration for these experiments is shown below.

```python
from model import HGCNDTAV2

model = HGCNDTAV2(
    cross_attention_layers="third_only",
    cross_num_heads=4,
    use_seq_smi_branch=True,
    bs_pool_alpha=0.3,
)
```

## Datasets

The training and validation sets were derived from PDBbind v2020. CASF-2016 and CASF-2013 served as benchmark test sets, and BDB2020+ served as an external test set. The manuscript describes the split construction and the conversion of binding affinities to the pK scale. [PDBbind](https://www.pdbbind-plus.org.cn/) · [LP-PDBBind](https://github.com/THGLab/LP-PDBBind)

| Split | Protein–ligand complexes |
| --- | ---: |
| Training | 18,027 |
| Validation | 1,000 |
| CASF-2016 | 285 |
| CASF-2013 | 195 |
| BDB2020+ | 112 |

## Environment

The Linux training environment used Python 3.8.20, PyTorch 2.4.1, and DGL 2.0.0, with CUDA 11.8 builds of PyTorch and DGL. The environment snapshot records package versions. Creating a fresh environment requires access to the matching CUDA wheels and confirmation of the RDKit distribution used in the original environment. [Environment snapshot](./environment.yml) · [PyTorch CUDA 11.8 wheels](https://download.pytorch.org/whl/cu118/) · [DGL installation guide](https://www.dgl.ai/pages/start.html)

## Repository contents

| File | Description |
| --- | --- |
| [model.py](./model.py) | BiGVR-DTA network architecture and forward pass. |
| [metrics.py](./metrics.py) | `compute_metrics(y_true, y_pred)` computes the concordance index (CI), Pearson correlation (R), RMSE, MAE, and residual SD after linear fitting. |
| [environment.yml](./environment.yml) | Conda and pip package versions recorded from the Linux training environment. |
| [README.md](./README.md) | Model overview, benchmark splits, and review scope. |
| [model.png](./model.png) | Architecture figure displayed above. |

Metrics can be recalculated from paired experimental and predicted affinities in the same sample order. Reproducing the benchmark predictions from checkpoints requires the fixed splits, prepared inputs, model weights, and evaluation workflow described in the manuscript.

