<div align="center">

# PBFNet: Image Fusion Based on Prior Information

**IEEE Transactions on Pattern Analysis and Machine Intelligence (TPAMI)**  
Volume 48, Issue 10, October 2026, pp. 11682–11699

**Congbing He · Zhenhong Jia · Hui Zhao · Sensen Song · Jiajia Wang · Fei Shi**

Xinjiang University

[Paper & Supplementary Material](https://doi.org/10.1109/TPAMI.2026.3690497) · [Data & Pretrained Models](https://drive.google.com/drive/folders/1hi1Vyg6Iwg4aBrGApyO38xUh8s767sTx?usp=drive_link) · [Citation](#citation)

</div>

Official implementation of **PBFNet** and its unified version **PBFNet-U**.

## Overview

PBFNet builds the fused image on a foundation of source-image prior information. A prior switch constructs this foundation, while the learned branch focuses on complementary information and detail enhancement. The framework combines Dense Residual Dense Blocks (DRDBs), channel attention, and a gradient-enhanced loss.

- **Prior-based fusion:** source-image priors provide the structural foundation of the output.
- **Feature extraction and integration:** DRDBs connect convolutional layers and blocks, and channel attention combines encoded features.
- **Task coverage:** multi-focus (MFF), multi-exposure (MEF), visible–infrared (VIF), and multimodal medical fusion (MMF), with a unified PBFNet-U variant.

## Network Architecture

![Overall architecture of PBFNet, including the prior switch, DRDBs, and channel attention](docs/assets/pbfnet-architecture.png)

*Figure 2 from the paper. The prior branch supplies the output foundation, and the learned encoder–decoder branch adds complementary information.*

## Qualitative Results

![Multi-focus fusion comparison on MFI-WHU and RealMFF, including PBFNet-U and PBFNet](docs/assets/pbfnet-mff-comparison.jpg)

*Figure 5 from the paper. Multi-focus fusion examples from MFI-WHU and RealMFF. PBFNet-U and PBFNet appear in the final two columns of the lower comparison panel.*

## Contents

- [Installation](#installation)
- [Data and pretrained models](#data)
- [MFF](#mff)
- [MEF](#mef)
- [VIF and target detection](#vif)
- [MMF](#mmf)
- [PBFNet-U](#pbfnet-u)
- [Notes](#please-note)
- [Citation](#citation)

## Installation
Use the following command to install the required dependencies:
```bash
### Install using Conda environment
pip install -r requirements.txt
```
## Data
Before running the program, download the training data, test data, and model files required for each 
task [here](https://drive.google.com/drive/folders/1hi1Vyg6Iwg4aBrGApyO38xUh8s767sTx?usp=drive_link). 
The folder name for each data is the same as the folder name in the program, so please do not change it. 
And make sure the file paths are consistent.

## MFF
### Testing
by executing the command:
```bash
python model_test_nolabel.py
```
The trained PBFNet model can be used for testing.
### Training
To retrain PBFNet, do:
```bash
python main.py
```
## MEF
### Testing
To get label-based test results first, run:
```bash
python model_test.py
```
To get unreferenced test results first, run:
```bash
python model_test_nolabel.py
```
### Training
To retrain PBFNet, do:
```bash
python main.py
```
## VIF
### Testing
To get the test results, run it directly:
```bash
python model_test.py
```
### Training
To retrain PBFNet, do:
```bash
python main.py
```
### Target detection
To get quantitative results for your target assay, run:
```bash
python OB2.py
```
To get a visualization of the target detection, run:
```bash
python object_dectect.py
```
## MMF
### Testing
To get test results for the MRI-PET and MRI-SPECT tasks, run them separately:
```bash
python model_test_PET.py
```
```bash
python model_test_SPECT.py
```
### Training
To retrain PBFNet on the MRI-PET and MRI-SPECT tasks, run them separately:
```bash
python main_PET.py
```
```bash
python main_SPECT.py
```
## PBFNet-U
### Testing
by executing the command:
```bash
python model_test.py
```
The trained PBFNet-U model can be used for testing.
### Training
To retrain PBFNet-U, do:
```bash
python main.py
```
## Please note:
Before running all programs, please make sure that you have downloaded the relevant data and saved it under 
the correct path. There are various parameter options set up in the program, I have set them up beforehand, 
if you have any changes, please modify them yourself. Test results on different devices may vary slightly.




## Citation

If you use this work in your research, please cite:

```bibtex
@article{he2026imagefusion,
  author  = {He, Congbing and Jia, Zhenhong and Zhao, Hui and Song, Sensen and Wang, Jiajia and Shi, Fei},
  title   = {Image Fusion Based on Prior Information},
  journal = {IEEE Transactions on Pattern Analysis and Machine Intelligence},
  year    = {2026},
  volume  = {48},
  number  = {10},
  pages   = {11682--11699},
  month   = oct,
  doi     = {10.1109/TPAMI.2026.3690497}
}
```

The architecture and comparison figures above are reproduced from the accompanying paper and retain their original attribution. Please refer to the publisher's terms for reuse of paper figures.
