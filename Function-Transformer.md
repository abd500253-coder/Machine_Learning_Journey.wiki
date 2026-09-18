# Function Transformer in Machine Learning

The **Function Transformer** is a preprocessing tool in `scikit-learn` used to apply a specified mathematical function to your dataset features. It helps transform non-linear relationships into linear ones, making data more suitable for models like Linear Regression or Logistic Regression.

---

## 🎯 Why Use Function Transformers?
Many parametric machine learning models assume that your numerical features are **normally distributed** (bell-curved). When your data is highly skewed, a Function Transformer can help stabilize variance and normalize the distribution.

### Common Transformations & Use Cases
* **Log Transform (`np.log1p`)**: Perfect for highly **right-skewed data** (e.g., house prices, income, wealth distribution). It compresses large values and stretches small values.
* **Reciprocal Transform (`1 / x`)**: Useful when the ratio or inverse relationship matters (e.g., converting *speed* to *time taken*).
* **Square Root Transform (`np.sqrt`)**: Often applied to count data (e.g., number of website clicks, population counts).

---

## 💻 Code Snippet (Scikit-Learn)

Here is a quick look at how to implement it inside a Google Colab notebook:

```python
import numpy as np
import pandas as pd
from sklearn.preprocessing import FunctionTransformer

# Sample skewed data (e.g., household incomes)
data = pd.DataFrame({'Income': [10000, 15000, 25000, 120000, 500000, 2000000]})

# Initialize the transformer with a Log function
log_transformer = FunctionTransformer(np.log1p, validate=True)

# Apply the transformation
data_transformed = log_transformer.transform(data)

print(data_transformed)
```

---

## ⚠️ Key Considerations
1. **Zero & Negative Values:** Taking the standard log of `0` or negative numbers results in undefined values (`-inf`). Always use `np.log1p` (which calculates \(\log(x + 1)\)) to safely handle zeros.
2. **Custom Functions:** You can pass any custom Python function or lambda function into `FunctionTransformer(your_custom_function)`.
