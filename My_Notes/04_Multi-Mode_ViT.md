> *This file is a learning note on the Vision Transformer (ViT).*

# Vision Transformer (ViT)

**The primary purpose of this model is to adapt the standard Transformer architecture for image processing tasks.**

---

## 1. Architecture
![alt text](image-89.png)

Compared to the original NLP Transformer, the standard ViT for image classification is structurally simpler because it only utilizes the **Encoder** block and does not require a Decoder.

---

## 2. Input of ViT
The raw input is an **Image**.

First, the original image is divided into fixed-size patches:
![alt text](image-90.png)

To understand this process conceptually, imagine slicing a large picture into a grid of smaller pictures and rearranging them in sequential order. However, in actual code implementation, we typically treat this patch extraction process as a **Convolutional calculation** (e.g., using a 2D convolution layer where both the kernel size and stride are equal to the patch size).

### 2.1 Classification Token (CLS Token)
![alt text](image-91.png)
Here, an extra learnable vector (the **CLS Token**) is prepended to the sequence of image patches. Its role is to aggregate global information from all patches to help with final classification tasks.

### 2.2 Positional Embedding
![alt text](image-92.png)
The purpose of adding positional embeddings remains exactly the same as in the original NLP Transformer: to retain the spatial layout and sequential positional information of the flattened image patches.

---

## 3. Encoder Architecture
![alt text](image-93.png)

The core structure of a ViT Encoder block consists of two primary sub-layers: 
* **Multi-Head Self-Attention (MSA)**
* **Multi-Layer Perceptron (MLP)**

When we want to obtain the final classification output, we only need to extract the output corresponding to the first column: the **Classification Token**. This token's final state is then fed into an MLP head to predict the image class.