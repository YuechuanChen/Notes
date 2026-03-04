*This file includes a simplified version realization of OpenAI's CLIP*

# OpenAI: CLIP
This model'aim is to tackle multiple function missions.
Traditional ViT has two drawbacks:
##### Limited labels
If the model has not learnt specific labels before, it can make correct prediction with inputs.
##### Style Transformation
If the data has distribution shift, then the model's prediction might be unbelievable.

The basic idea of CLIP is to use both text inf and image inf, then calculate their relation to train.