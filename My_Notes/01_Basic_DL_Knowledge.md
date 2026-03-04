> *This file is a Deep Learning note.*
> *Reference: Bilibili Uploader: Laopao.*

# Deep Learning Basics

## 1. Neural Network

### 1.1 Basic Neural Network Structure
![alt text](image-1.png)

This represents a basic **Fully Connected Neural Network (FC-NN)**, which is divided into three main components: 
* **Input Layer**
* **Hidden Layer(s)**
* **Output Layer**

### 1.2 The Unit of an FC-NN
![alt text](image.png)

This picture illustrates the structure of a single neural unit, which is biologically inspired by a human neuron. 

* **$X$** represents the input data.
* **$W$** represents the weight matrix. 

After performing a **Summation** and passing the result through an **Activation Function**, we obtain the final **output**. Naturally, the weight matrix **$W$** is highly critical in an FC-NN.

### 1.3 Activation Function (AF)

#### 1.3.1 What is an AF?
Generally speaking, an Activation Function applies a **non-linear transformation**. However, in certain special cases, linear activation functions are also used.

#### 1.3.2 Why do we need an AF?
*Technical Correction:* The primary purpose of an AF is to introduce non-linearity, enabling the network to learn complex patterns and preventing it from behaving like a simple linear model. This greatly enhances the network's learning capacity and efficiency. Detailed mathematical explanations are omitted here.

#### 1.3.3 Typical AFs
* **Sigmoid**
* **Tanh**
* **ReLU**
* **Leaky ReLU**

*The specific mathematical expressions for these functions will not be covered here.*

---

### 1.4 Forward Propagation
![alt text](image-2.png)
> *Note: The **Activation Function (AF)** is omitted in the illustration above.*

Forward propagation is the computational process of obtaining the final output from the given input. It is conceptually similar to evaluating a mathematical function's value during an exam.

### 1.5 Loss Function
Once we have designed a Neural Network and initialized its weight matrix **$W$**, we must train it to achieve optimal performance. During training, we use a **Loss Function (LF)** to evaluate the network's performance and guide its improvement.

A widely used Loss Function is the **Mean Squared Error (MSE)**:

$$
J(x) = \frac{1}{2m} \sum_{i=1}^n (f(x_i) - y_i)^2
$$

#### Loss Function and Backpropagation:
*Technical Correction:* Backpropagation is the process of calculating the gradients of the Loss Function with respect to the weight matrix **$W$** and other **parameters**. These gradients indicate how the weights should be adjusted to minimize the loss.

### 1.6 Gradient Descent
*Technical Correction: Backpropagation calculates the gradients, while Gradient Descent is the optimization algorithm that utilizes those gradients to dynamically update the weights.*

![alt text](image-4.png)

The core concept of Gradient Descent is to iteratively update the parameters through constant revision to find the optimal point (the minimum of the loss function) where the model performs best.

![alt text](image-5.png)

To update the weights, we use the following formula:

$$
w = w - \alpha \frac{\partial J(w)}{\partial w}
$$

Here, $\alpha$ represents the **learning rate**, which controls the optimization step size (speed). A common empirical value for $\alpha$ falls between $0.01$ and $0.001$.

---

### 1.7 Shortcomings of FC-NN
Let's use an example to discuss this. Consider the picture below:

![alt text](image-9.png)

*Technical Correction:* This picture has a size of $28 \times 28 \times 3$. This means the input will contain **2,352 input features** ($28 \times 28 = 784$ pixels, each with 3 color channels)! That is a massive number of inputs to process.

Furthermore, because a Fully Connected layer must flatten the two-dimensional spatial structure into a one-dimensional vector, the spatial relationships and positional context between pixels are completely lost. Fortunately, a Neural Network with Convolutional layers (CNN) can successfully solve this issue.

---

## Inserted Content: Images in Computers
Contemporary computers store images as matrices of numerical values representing pixels, as shown below:

<div style="display: flex; justify-content: space-between; width: 100%;">
  <img src="image-6.png" alt="alt text" width="49%" />
  <img src="image-7.png" alt="alt text" width="49%" />
</div>

<br>

![alt text](image-8.png)

Each pixel is stored as numerical values (e.g., color channel intensities).

---

## 2. Convolution Calculation
**Main Elements:** Input / Output, Kernel (Filter), Stride, Padding (maintains the feature matrix size), Bias, Pooling (performs dimensional reduction on the feature matrix), and Channels.

Since I am quite familiar with these concepts, detailed explanations are skipped here.

If I were to summarize the primary function of Convolution Calculation in one phrase, it would be: **Extracting Image Features**.

#### Supplementary Content: Multiple Channels Convolution Calculation
![alt text](image-10.png)

---

## 3. Basic Structure of CNN
![alt text](image-11.png)

<br>

> *End of Basic Knowledge*