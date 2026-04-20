# Deep Learning-Based Image Stitching Using RDISNet
## First Review Presentation (5-7 Minutes)

**Team Members:** [Your Names]
**Guide:** [Guide Name]

---

# Slide 1: Problem Statement & Objective

## What is Image Stitching?
Combining multiple overlapping images to create a seamless panoramic view

## Challenges with Traditional Methods (SIFT, SURF, ORB)

- ❌ Poor performance with non-planar scenes and parallax
- ❌ Visible seams and blending artifacts
- ❌ Sensitivity to lighting and exposure variations
- ❌ Require manual parameter tuning
- ❌ Fail in texture-less regions

## Research Objective

**Develop an efficient deep learning-based image stitching system that:**
- ✅ Handles complex geometric transformations automatically
- ✅ Produces seamless panoramas without visible artifacts
- ✅ Works robustly with parallax and lighting variations
- ✅ Achieves competitive quantitative performance (PSNR, SSIM)

---

# Slide 2: Literature Survey

## Overview of 5 Research Papers (2014-2022)

### Paper 1: Unsupervised Deep Image Stitching (UDIS) ⭐ BASE PAPER
**Nie et al., IEEE TIP 2021** | https://arxiv.org/abs/2106.12859
- **Contribution:** First unsupervised deep learning framework for image stitching
- **Methodology:** Dual-path encoder-decoder with spatial transformer networks, feature reconstruction
- **Dataset:** UDIS-D (6,000+ real-world image pairs)
- **Strengths:** State-of-the-art performance, code publicly available
- **Limitations:** Requires large dataset, higher computational cost

### Paper 2: Deep Rectangling for Image Stitching
**He et al., CVPR 2022** | https://arxiv.org/abs/2203.03831
- **Contribution:** Jointly optimizes stitching and rectangling (removes irregular borders)
- **Methodology:** ResNet-34 backbone, mesh deformation network, boundary optimization
- **Dataset:** DIR-D (2,500 image pairs)
- **Limitations:** Fixed mesh resolution, slower inference

### Paper 3: Parallax-Tolerant Image Stitching (PTIS)
**Zhang & Liu, CVPR 2014** | Traditional optimization-based
- **Contribution:** Handles parallax using local warping and energy optimization
- **Methodology:** SIFT feature matching, coarse-to-fine mesh warping
- **Limitations:** Not end-to-end trainable, requires manual tuning

### Paper 4: Two-Stage Neural Network for Image Stitching
**Li et al., IEEE Access 2020**
- **Contribution:** Separates alignment and blending, fast inference
- **Methodology:** CNN predicts homography + U-Net for blending
- **Limitations:** Lower quality, assumes planar scenes only

### Paper 5: Deep Image Stitching with Dual Attention
**Nie et al., Pattern Recognition 2022**
- **Contribution:** Dual attention (spatial + channel) focuses on overlapping regions
- **Methodology:** ResNet-50 with attention modules, progressive upsampling
- **Limitations:** Higher memory footprint, code not available

---

# Slide 3: Research Gap & Proposed Solution

## Identified Research Gaps

### Gap 1: Limited Use of Transformers
- Most papers use CNNs with limited receptive fields
- **Opportunity:** Leverage transformers for global attention

### Gap 2: Multi-Scale Feature Extraction
- Single-scale or limited multi-scale approaches
- **Opportunity:** Systematic multi-scale using dilated convolutions

### Gap 3: Efficiency vs Quality Trade-off
- High-quality methods are computationally expensive
- **Opportunity:** Balanced architecture for practical deployment

### Gap 4: Feature Fusion Strategy
- Simple concatenation or addition
- **Opportunity:** Intelligent fusion using attention

---

## Proposed Solution: RDISNet

### Key Innovations:

**1. Transformer-Based Context Fusion Module**
- Global self-attention mechanism (8 heads, 2 layers)
- Understands spatial relationships across entire images

**2. Multi-Scale Dilated BNRCU Blocks**
- Parallel dilated convolutions with rates [1, 2, 4]
- Captures fine details and large context simultaneously

**3. Dual-Encoder Architecture**
- Separate processing paths for each input image
- End-to-end trainable design

**4. Efficient Implementation**
- Balanced quality and speed
- Suitable for real-world deployment

---

# Slide 4: Methodology & Implementation

## RDISNet Architecture

```
Input Image 1 (I1)              Input Image 2 (I2)
       ↓                                ↓
   Encoder 1                        Encoder 2
  (Dilated BNRCU)                 (Dilated BNRCU)
       ↓                                ↓
       └────────→ Concatenate ←─────────┘
                      ↓
              Fusion Convolution
                      ↓
          Context Fusion Module
             (Transformer)
                      ↓
                  Decoder
                      ↓
            Stitched Panorama
```

### Component Details:

**Dilated BNRCU Blocks:**
- Three parallel dilated convolutions (rates: 1, 2, 4)
- Batch normalization + LeakyReLU
- Residual connection for gradient flow

**Context Fusion Module:**
- Flatten spatial dimensions to token sequence
- 2-layer transformer encoder (8 heads, 64 dimensions)
- Global attention across all spatial locations
- Reshape back to spatial format

**Decoder:**
- Upsampling (2× scale) + refinement convolutions
- Output: RGB panorama with Sigmoid activation

---

## Implementation Steps

**Step 1: Dataset Generation**
- COCO images → Split into overlapping pairs (I1, I2)
- Apply random perspective transformations
- Generate 1,000+ training triplets with ground truth

**Step 2: Model Implementation**
- Build dual encoders with dilated BNRCU blocks
- Implement transformer-based context fusion
- Create decoder for panorama reconstruction

**Step 3: Training Pipeline**
- Framework: PyTorch with CUDA acceleration
- Loss: Mean Squared Error (MSE)
- Optimizer: Adam (learning rate = 0.0001)
- Training: 30 epochs with checkpointing

**Step 4: Evaluation**
- Quantitative: PSNR, SSIM, MSE, Inference Time
- Qualitative: Visual inspection, seam visibility, alignment
- Comparison: Traditional methods vs UDIS baseline

---

# Slide 5: Expected Outcomes & Conclusion

## Deliverables

### 1. Trained RDISNet Model
- Fully trained weights ready for deployment
- Reproducible training pipeline with checkpoints

### 2. Comprehensive Evaluation
- Quantitative metrics (PSNR, SSIM, MSE)
- Qualitative visual comparisons
- Performance analysis vs baseline methods

### 3. Complete Documentation
- Technical documentation and user guide
- Well-commented implementation code

---

## Research Contributions

1. **Architectural Innovation:** First transformer-based context fusion for image stitching
2. **Multi-Scale Processing:** Systematic dilated convolutions for comprehensive feature extraction
3. **End-to-End Solution:** Single trainable network optimized for seamless stitching
4. **Empirical Validation:** Thorough evaluation against state-of-the-art methods

---

## Conclusion

### Summary:
- **Problem:** Traditional image stitching methods produce visible seams and fail with parallax
- **Survey:** Analyzed 5 state-of-the-art papers; UDIS (2021) selected as base paper
- **Gap:** Limited transformer usage and multi-scale feature extraction
- **Solution:** RDISNet with Context Fusion Module + Dilated BNRCU blocks
- **Status:** Architecture implemented, training pipeline ready

### Expected Impact:
- Improved stitching quality through global attention
- Systematic multi-scale feature exploitation
- Practical system for real-world applications

---

## References

**Primary Literature:**
[1] L. Nie et al., "Unsupervised Deep Image Stitching," IEEE TIP, 2021. https://arxiv.org/abs/2106.12859
[2] K. He et al., "Deep Rectangling for Image Stitching," CVPR, 2022. https://arxiv.org/abs/2203.03831
[3] F. Zhang & F. Liu, "Parallax-Tolerant Image Stitching," CVPR, 2014.
[4] J. Li et al., "Two-Stage Neural Network for Image Stitching," IEEE Access, 2020.
[5] L. Nie et al., "Deep Image Stitching with Dual Attention," Pattern Recognition, 2022.

**Supporting:**
[6] A. Vaswani et al., "Attention Is All You Need," NeurIPS, 2017. (Transformer foundation)
[7] F. Yu & V. Koltun, "Multi-Scale Context Aggregation by Dilated Convolutions," ICLR, 2016.

---

# Thank You!

## Questions & Discussion

**We welcome your feedback and suggestions!**

---

**End of Presentation**
