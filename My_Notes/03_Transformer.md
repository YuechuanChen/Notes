> *This file is a detailed learning record covering Transformer theory and hands-on implementation.*

# Transformer Knowledge

## 1. Architecture
![alt text](image-56.png)
*(An overall description of the architecture will be expanded upon here.)*

---

## 2. Composition Parts

### 2.1 Input Data
**The Process:** Word to Number (Tokenization & Vectorization)

`Word Data` $\rightarrow$ `Split into Tokens` $\rightarrow$ `Vectors (e.g., One-Hot Vector)`
![alt text](image-57.png)

* **Token**: A discrete unit of text (e.g., a single word or subword).

*Technical Note:* Using One-Hot Vectors is generally unreasonable because it creates highly sparse matrices, wasting significant computational resources. Furthermore, One-Hot Vectors cannot represent the semantic relationships or similarities between different words.

### 2.2 Word Embedding
**Word Embedding Matrix**: 
![alt text](image-58.png)

* The length of the Word Embedding Matrix is $V$, representing the vocabulary size (number of unique words).
* The dimension (height) of the Matrix is $d_{model}$, representing the semantic richness (feature dimensions) of each word.

This matrix is initially randomized and continuously optimized during the training process. If we visualize the fully trained embeddings, we will find that words sharing common semantic features cluster closer together in the high-dimensional space:
![alt text](image-59.png)

### 2.3 Positional Encoding
Since Transformers do not process text sequentially (like RNNs), they need Positional Encoding to understand the order of words.

The mathematical expression for Positional Encoding is:
$$
\begin{aligned}
PE(pos, 2i) &= \sin\left( \frac{pos}{10000^{\frac{2i}{d_{\text{model}}}}} \right) \\
PE(pos, 2i+1) &= \cos\left( \frac{pos}{10000^{\frac{2i}{d_{\text{model}}}}} \right)
\end{aligned}
$$
Where $pos$ represents the word's position in the sequence, and $i$ represents the dimension index.

**Example Illustrations:**
***1***
![alt text](image-60.png)

***2***
![alt text](image-61.png)

### 2.4 Self-Attention Mechanism
This mechanism calculates the degree of semantic relevance between every word in a sentence.

![alt text](image-62.png)
$$
\begin{aligned}
\boldsymbol{q}^1 &= W^q \boldsymbol{a}^1 \\
\boldsymbol{k}^1 &= W^k \boldsymbol{a}^1 \\
\boldsymbol{k}^2 &= W^k \boldsymbol{a}^2 \\
\boldsymbol{k}^3 &= W^k \boldsymbol{a}^3 \\
\boldsymbol{k}^4 &= W^k \boldsymbol{a}^4
\end{aligned}
$$

![alt text](image-63.png)
$$
\begin{aligned}
\boldsymbol{v}^1 &= W^v \boldsymbol{a}^1 \\
\boldsymbol{v}^2 &= W^v \boldsymbol{a}^2 \\
\boldsymbol{v}^3 &= W^v \boldsymbol{a}^3 \\
\boldsymbol{v}^4 &= W^v \boldsymbol{a}^4
\end{aligned}
\quad\quad
b^1 = \sum_i \alpha_{1,i}' \boldsymbol{v}^i
$$
Thus, the output $\boldsymbol{b}$ is a weighted sum of values, containing the contextual relevance from other words in the sequence.

Let's use a matrix example to illustrate the process more clearly:
![alt text](image-64.png)
Here: 
* "我" = $a_1$, "喜欢" = $a_2$, "打" = $a_3$, "篮球" = $a_4$
* Sequence length $L = 4$, Embedding dimension $d = 512$

The **RED MATRIX** shows how each word logically connects to other words, including itself. A higher number indicates a stronger semantic correlation. This number is called the **Attention Score**, and the red matrix is consequently known as the **Attention Score Matrix**. 
In the matrix on the bottom right, each row stands for the final contextualized outputs $b_1$, $b_2$, $b_3$, and $b_4$.

### 2.5 Multi-Head Attention Mechanism
The Multi-Head Attention mechanism expands on Self-Attention by running multiple independent attention calculations in parallel.
![alt text](image-65.png)

The image above demonstrates this mechanism. For the same input, we now utilize 8 separate "heads" (8 different $Q$, $K$, $V$ calculation channels). Ultimately, we concatenate the outputs from all these channels.

***Note***: The concatenated matrix has a dimension of $L \times 8d_k$.
Each head's attention calculation is defined as:
$$
\text{head}_i = \text{Attention}(XW_i^q, XW_i^k, XW_i^v)
$$
And the final unified output is computed as:
$$
\text{MHA}(X) = \text{Concat}(\text{head}_1, \dots, \text{head}_h)W^O
$$
The primary function of the weight matrix $W^O$ is to project the concatenated matrix back to the expected output dimension ($d_{model}$).

### 2.6 Masked Attention

#### Padding Mask
The core concept of the Padding Mask is to ensure all input sequences within a batch have the exact same length, allowing the GPU to process them in parallel efficiently.
![alt text](image-66.png)

The Padding Mask assigns a **negative-infinite** value to padding tokens. When passed through the Softmax function, these positions effectively become zero, ensuring the model ignores the artificial padding tokens during attention calculations. 

*(There are many other types of Mask Mechanisms, but we will not expand on them here.)*

### 2.7 Cross-Attention Mechanism
The Cross-Attention Mechanism operates similarly to Self-Attention, but with a fundamental difference in its input sources:
![alt text](image-71.png)

In Cross