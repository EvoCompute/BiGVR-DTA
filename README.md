# BiGVR-DTA

![BiGVR-DTA architecture showing graph encoding, bidirectional cross-attention, residue weighting, sequence encoding, and affinity prediction](./model.png)

BiGVR-DTA predicts protein-ligand binding affinity from a protein pocket residue graph, a ligand atom graph, the protein sequence, and the ligand SMILES string. This repository provides the model implementation, training and evaluation code, metric definitions, the recorded software environment, and the model architecture figure.

## Model overview

The protein residue graph and ligand atom graph are processed by separate three-layer GatedGCN encoders. Four-head bidirectional cross-attention is applied after the third graph layer. Feature-wise gates fuse each node's intra-graph representation with its cross-attention message.

For protein readout, a residue scoring head receives the fused residue representation and its interaction gate vector. Its sigmoid scores weight the residue features in a weighted-mean pooling path. The protein graph representation combines this weighted mean with feature-wise max pooling using weights of 0.3 and 0.7, respectively. The ligand graph representation is obtained by feature-wise max pooling. Separate three-layer 1D CNNs encode the protein sequence and ligand SMILES. The graph and sequence/SMILES representations are concatenated and passed to an MLP for affinity prediction.

The residue scoring head is optimized end to end through the affinity regression objective and the weighted pooling path. The detailed architecture and training settings are described in the manuscript and Supporting Information.

## Data and evaluation

The training and validation sets were derived from PDBbind v2020. CASF-2016 and CASF-2013 were used as benchmark test sets, and BDB2020+ was used as an external test set. The prepared graph data, fixed dataset split files, and model checkpoints are not included in this repository. Reproducing the benchmark predictions therefore requires those inputs in addition to the files provided here.

## Environment

The Conda environment specification is provided in `environment.yml`. It records the software packages used for the Linux experiments. Installation may require the CUDA-compatible PyTorch and DGL packages specified by that environment.

```bash
conda env create -f environment.yml
conda activate bigvr-dta
```

## Repository contents

| File | Description |
| --- | --- |
| `model.py` | BiGVR-DTA architecture and forward pass. |
| `train.py` | Model training, validation-based checkpoint selection, and training logs. |
| `eval_saved_best.py` | Loads a saved checkpoint and evaluates it on configured benchmark splits. |
| `biedgeDataset.py` | Dataset loading and batching for prepared protein-ligand graph data. |
| `metrics.py` | Computes CI, Pearson correlation, RMSE, MAE, and SD from experimental and predicted affinities. |
| `environment.yml` | Conda and pip package versions for the recorded environment. |
| `model.png` | BiGVR-DTA architecture figure. |
| `README.md` | Project overview and descriptions of the supplied files and results. |

The repository contains the implementation and environment record shown above. It does not include the prepared graph inputs, model checkpoints, or the CSV result tables used for the supplementary analyses.
