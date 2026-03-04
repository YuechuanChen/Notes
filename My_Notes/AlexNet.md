*This file includes the learning and experiments on AlexNet.*

# AlexNet

## 1. Structure
![alt text](image-13.png)
##### Differences between AlexNet and LeNet
1. **Deeper**: AlexNet has 8 layers.
2. **AF**: AlexNet uses ReLU activation function.
3. **Pooling**: AlexNet uses Max-pooling instead of Average-pooling.
4. **Dropout Operation**: deactivate some neurons, avoid overfitting.

Attachment: Typical parameter of AlexNet.
![alt text](image-14.png)

## 2. Network Summary
1. Very close design conception with LeNet.
2. Larger kernel size.
3. ReLU activation function accelerates convergence speed.
4. Adopting Dropout stategy, avoiding overfitting.
5. Using Max-Pooling, enhancing the richness of features.
6. Using Data Augmentation.