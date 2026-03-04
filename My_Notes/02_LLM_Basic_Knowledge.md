> *This file introduces the basic background and concepts of Large Language Models (LLMs).*
> *The resource of the images is Bilibili UP: LLM张老师.*

# Large Language Models (LLM) Basics

## The Very Beginning: Attention
The foundational paper, ***Attention Is All You Need***, first proposed the revolutionary architecture known as the **Transformer**.

## How Does *GPT* Answer Your Question?
![alt text](image-29.png)

Simply speaking, an LLM is a complex neural network that generates outputs based on the provided inputs. The generation process happens sequentially, **token by token** (often loosely referred to as word by word):
![alt text](image-30.png)

## What Does an LLM Look Like in Code?
![alt text](image-31.png)

Typically, all model parameters (weights) are stored in a single file, and a script (such as a `.c` file in lightweight implementations) is used to load the specific parameters and execute the model computations.

---

## Paper Reading: *Attention Is All You Need*
Let's dive into the core concepts. Our focus here is to gain an overall insight into the Transformer architecture without getting entirely lost in the complex mathematics.
![alt text](image-32.png)

#### General Workflow:
1. Text is converted into numbers (Tokens).
2. Numbers are converted into vectors (Embedding).
3. The data passes through network calculations (repeated Transformer blocks).
4. The network outputs a list of probabilities to find the most likely next word.

### 1. Tokenization
![alt text](image-33.png)
There are generally two approaches to tokenizing text:

##### 1. Typical / Sequential Tokenization
![alt text](image-34.png)
This method slices the text strictly in order, without capturing deep morphological relations.

##### 2. Third-Party Libraries (Subword Tokenization)
![alt text](image-35.png)
This is exactly how ChatGPT's tokenization works (e.g., using libraries like Tiktoken). In most cases, tokenizing according to word roots or subwords greatly improves the efficiency of tokenization and helps the model handle unseen words.

### 2. Positional Encoding
This process ensures the model understands the exact position of each word in a sentence.
![alt text](image-36.png)
Without positional encoding, the model would treat the input like a "bag of words" and lose the sequential order. This would lead to severe ambiguity during training, as the same word can have different meanings depending on its position.

Let's use an example to see how this process works:

##### Step 1: Get the Embedding Vector
![alt text](image-37.png)
Every token is mapped to a fixed-dimensional vector. This vector represents the core semantic information of the word.

##### Step 2: Get the Position Vector
![alt text](image-38.png)
The image above shows a simple position vector. The size of this vector is strictly the same as the embedding vector.

In the original paper, the authors used mathematical functions (sine and cosine) to perform positional encoding:
![alt text](image-40.png)
*Technical detail:* This sinusoidal method avoids "position explosion". If we simply used absolute linear positions (1, 2, 3...), the value for the 1000th position would literally be 1000, which would overwhelm the embedding values! The sine/cosine functions keep the values bounded.

##### Step 3: Combine the Vectors
![alt text](image-41.png)
The final step is to simply add the two vectors together. The resulting vector now contains **both semantic word information and spatial position information**. 
This combined vector is the actual input sent to the model layers.

---

### 3. Transformer Blocks
![alt text](image-42.png)
This is where the core **Attention mechanism** is utilized. Fundamentally, the Attention mechanism consists of numerous complex matrix multiplications. Since this part is critical, we will break it down below.

##### 1. Matrix Multiplication: Semantic Relation Learning
![alt text](image-43.png)
Initially, embedding weights are randomly initialized. Through training and matrix multiplications, the network learns to map out a word-word semantic relationship matrix.

##### 2. Feed-Forward Neural Network
Standard deep learning layers. (Details omitted here).

##### 3. Normalization and Softmax
Standard normalization techniques used in deep learning. (Details omitted here).

##### 4. Attention: Q, K, V
![alt text](image-44.png)
The image above shows an input batch size of 4, a context length of 16, and an embedding dimension of 512.

![alt text](image-45.png)
The input data is projected to create three distinct matrices: **Query ($Q$), Key ($K$), and Value ($V$)**. The weight matrices $W_q$, $W_k$, and $W_v$ are randomly initialized at first and continuously updated during the training process.

![alt text](image-46.png)
**Multi-Head Attention:** Here we split $Q$, $K$, and $V$ by their feature dimensions. In the image above, the $K$ matrix is split into 4 "heads". Each head processes 128 dimensions ($4 \times 128 = 512$). We use multi-head splitting to allow the model to learn different types of relationships simultaneously and to optimize hardware performance.

***Calculation of $QK^T$:***
![alt text](image-47.png)

***Attention Score Formula:***
$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_{key}}}\right)V
$$
Here, $\sqrt{d_{key}}$ acts as a scaling factor related to the dimension of each head, preventing the dot products from growing too large.

![alt text](image-49.png)
The `softmax()` function is applied to each row to convert the scores into probabilities (which sum to 1).

***Masking (Causal Mask)***
![alt text](image-48.png)
*Technical Correction:* Here, we mask