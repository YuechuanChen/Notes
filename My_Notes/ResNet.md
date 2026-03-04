*This file includes the learning and experiments on ResNet.*

# ResNet

The core part of ResNet is the ***Residual Block***.
This Network is very ***DEEP***.

### Before:
we talks about the specific content of ResNet, let's focus on some critical issues.

#### 1. Loss Increase
No residual connect included, with same dataset, the deeper a net is, the higher error it will have.
![alt text](image-16.png)

The source of this problem is ***"Gradient Loss"*** or ***"Gradient Explosion"***. Even though ***Dropout*** strategy can somehow resolve this, it can not deal with very deep network.

## 1. Structure
![alt text](image-17.png) 
The basic mathematical expression of Reisual Connect is very simple:
$$
x = {\ h(x)} + x
$$
It just creates a ***side road*** to include a residual addition to the output. So, due to this feature, we must keep the size of reidual connection data same as the output data's size.
***This operation helps ResNet keep previuos features and thus maintain a stable accuracy***.

#### *Note: Batch Normalization*
Even this is a concept that should be included, we stil explain it again here:

***Supposing*** :
that you are using a set of data to make prediction or classification. But the features's value is not the same scale. Like the maximum speed of a bike_A's price is 1000 dollars, and its speed is 5m/s.
So these two different features can cooperatively decide what kind ok item it could be.
However, before doing classification, we must make those features' value a same scale, that's what BN created for.

In a theoretical way, we can illustrate the process by this:
![alt text](image-18.png)

The result of experiment demonstrates that the application of BN the enhances the ***efficiency*** of Gradient Descent.

In summary, BN is a process of ***learning how to scale different features*** to accelerate the learning process.

**e.g.** 
Here use a simple example to show the practical effect of BN.
![alt text](image-19.png)
The image above shows how BN process help avoid Gradient Loss.
Like the left graph, all data is located in negative axis, which means ***Sigmoid AF*** would have obvious Gradient. Therefore, we use BN to relocate all data into a Gradient-Obvious range, just as the right graph shows.

## 2. Network Parameters
This is a ResNet-18's example:
![alt text](image-20.png)
Detailed parameter would be shown here.

![alt text](image-28.png)