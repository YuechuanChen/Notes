> *This file is a learning note on an acceleration method for Transformers: **KV Cache**.*

As we know, the computational process of a Transformer requires significant resources to handle QKV (Query, Key, Value) matrix calculations. However, there is a method that relieves the resource pressure during these calculations by using cache to store specific matrix values as they are processed. This optimization method is known as **KV Cache**.

*We will avoid overly complicated theory here and use practical examples instead.*

# Concept of KV Cache 
## Step 1
![alt text](image-94.png)
The first step (processing the initial prompt) is exactly the same whether KV Cache is used or not.

## Step 2
![alt text](image-95.png)
*Technical Correction:* The difference becomes clear in the second step. With the cache mechanism, we store token1's **K (Key)** and **V (Value)** matrices. 
Therefore, when we generate token2, we only need to calculate the **Q (Query)** matrix for token2. We do not have to recalculate token1's K and V matrices; we simply retrieve them from the cache to compute the attention scores.

## Step 3
![alt text](image-96.png)
Repeat the operations above for each subsequent token, continuously appending the new K and V values to the cache. That is the core mechanism of KV Cache!

---

# MInference: Implementation on vLLM
*We will replicate the project using Lourdle/Llama-3-8B-Instruct-262k.*

## Introduction to MInference
MInference is a library that accelerates the pre-filling stage of Large Language Models using three different sparse matrix strategies. With the help of MInference, the pre-filling stage speed of an LLM can be enhanced by 10x or more!

## 1. Download Model via SSH

## 2. Download GitHub Repository

## 3. Project Inspection
![alt text](image-97.png)
The original repository is `MInference-main`, and `run_minference.py` is the execution program. The vLLM model is stored in the `Qwen-2.5-7B-Instruct` folder.

Using an inspection file to test whether the model was correctly downloaded:
![alt text](image-98.png)
Although we call it a "test file", simply speaking, it is just a script pattern that includes some key tools and dependencies of the model.

## 4. MInference Acceleration Tool Installation
```bash
pip install minference