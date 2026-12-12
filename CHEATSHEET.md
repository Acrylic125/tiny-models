# Cheatsheet

## Activation Functions and Derivatives

- Linear $f(u) = u$: $\quad f'(u) = 1$
- Sigmoid $f(u) = \frac{1}{1 + e^{-u}}$: $\quad f'(u) = y(1 - y)$
- Tanh $f(u) = \frac{e^{u} - e^{-u}}{e^{u} + e^{-u}}$: $\quad f'(u) = 1 - y^2$

## Gradient Descent (single neuron)

- Terms: $\mathbf{x}$ input, $d$ target, $\mathbf{w}$ weights, $b$ bias, $\alpha$ learning rate, $f$ activation, $f'$ its slope.
- Forward: $u = \mathbf{w}^T\mathbf{x} + b$, $\quad y = f(u)$
- Cost: $J = \frac{1}{2}(d - y)^2$

**SGD** (one example at a time, shuffle each epoch)

$$\mathbf{w} \leftarrow \mathbf{w} + \alpha\,(d - y)\,f'(u)\,\mathbf{x}$$

$$b \leftarrow b + \alpha\,(d - y)\,f'(u)$$

**GD** (all $P$ examples, one update per epoch)

- $X$: one row per example. $\mathbf{1}_P$: column of $P$ ones. $\odot$: element-wise product.

$$\mathbf{u} = X\mathbf{w} + b\,\mathbf{1}_P, \quad \mathbf{y} = f(\mathbf{u})$$

$$\mathbf{w} \leftarrow \mathbf{w} + \alpha\,X^T\big[(\mathbf{d} - \mathbf{y}) \odot f'(\mathbf{u})\big]$$

$$b \leftarrow b + \alpha\,\mathbf{1}_P^T\big[(\mathbf{d} - \mathbf{y}) \odot f'(\mathbf{u})\big]$$


## Logistic Regression

- **Activation** = probability: $f(u) = \sigma(u) = \frac{1}{1 + e^{-u}} = P(y=1 \mid \mathbf{x})$
- **Output** = class label, from a threshold on the activation: $y = 1$ if $f(u) > 0.5$, else $0$. Activation ≠ output.

**Training: GD vs SGD** (cross-entropy loss)

| | GD | SGD |
|---|---|---|
| Data | $(X, \mathbf{d})$ | $(\mathbf{x}_p, d_p)$ |
| Loss | $J = -\sum_{p=1}^{P} d_p\log f(u_p) + (1-d_p)\log(1-f(u_p))$ | $J_p = -d_p\log f(u_p) - (1-d_p)\log(1-f(u_p))$ |
| Input | $\mathbf{u} = X\mathbf{w} + b\mathbf{1}_P$ | $u_p = \mathbf{w}^T\mathbf{x}_p + b$ |
| Activation | $f(\mathbf{u}) = \frac{1}{1+e^{-\mathbf{u}}}$ | $f(u_p) = \frac{1}{1+e^{-u_p}}$ |
| Output | $\mathbf{y} = \mathbb{1}(f(\mathbf{u}) > 0.5)$ | $y_p = \mathbb{1}(f(u_p) > 0.5)$ |
| $\mathbf{w}$ update | $\mathbf{w} \leftarrow \mathbf{w} + \alpha X^T(\mathbf{d} - f(\mathbf{u}))$ | $\mathbf{w} \leftarrow \mathbf{w} + \alpha(d_p - f(u_p))\mathbf{x}_p$ |
| $b$ update | $b \leftarrow b + \alpha\mathbf{1}_P^T(\mathbf{d} - f(\mathbf{u}))$ | $b \leftarrow b + \alpha(d_p - f(u_p))$ |

- No $f'(u)$ term: it cancels against the cross-entropy derivative. Update = error $\times$ input.

## Linear Regression

- Linear neuron: $f(u) = u$, so **activation = output** (a real number, no threshold). $f'(u) = 1$.

**Training: GD vs SGD** (squared-error loss)

| | GD | SGD |
|---|---|---|
| Data | $(X, \mathbf{d})$ | $(\mathbf{x}_p, d_p)$ |
| Loss | $J = \frac{1}{2}\sum_{p=1}^{P}(d_p - u_p)^2$ | $J_p = \frac{1}{2}(d_p - u_p)^2$ |
| Input | $\mathbf{u} = X\mathbf{w} + b\mathbf{1}_P$ | $u_p = \mathbf{w}^T\mathbf{x}_p + b$ |
| Activation | $f(\mathbf{u}) = \mathbf{u}$ | $f(u_p) = u_p$ |
| Output | $\mathbf{y} = \mathbf{u}$ | $y_p = u_p$ |
| $\mathbf{w}$ update | $\mathbf{w} \leftarrow \mathbf{w} + \alpha X^T(\mathbf{d} - \mathbf{u})$ | $\mathbf{w} \leftarrow \mathbf{w} + \alpha(d_p - u_p)\mathbf{x}_p$ |
| $b$ update | $b \leftarrow b + \alpha\mathbf{1}_P^T(\mathbf{d} - \mathbf{u})$ | $b \leftarrow b + \alpha(d_p - u_p)$ |

- Same update form as logistic: error $\times$ input. Only the loss and activation differ.

## Linear Separability and Hidden Layers

![Each neuron draws one boundary; a combiner neuron merges them into a bent boundary](assets/linear-separability-hidden-layers.png)
