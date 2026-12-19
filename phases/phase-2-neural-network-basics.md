# Phase 2: neural network basics

**Goal:** understand every line of a small network that predicts an aircraft's position. Run [`examples/phase2_trajectory_nn.py`](../examples/phase2_trajectory_nn.py) first.

## The idea, in optimization terms

A neural network is a function with many adjustable parameters, $\hat y = f_\theta(x)$. Training is an unconstrained optimization problem:

$$\min_\theta \frac{1}{N}\sum_{k=1}^{N} \lVert f_\theta(x_k) - y_k \rVert^2$$

| You already know | In machine learning |
|---|---|
| Decision variables | Weights θ |
| Cost function | Loss |
| Gradient | Backpropagation, the chain rule (`loss.backward()`) |
| Iteration | Step (one batch) |
| Step size | Learning rate |
| CasADi automatic differentiation | PyTorch autograd |
| Interior point / Newton | Adam: first-order, cheap, uses noisy gradients |

The important difference is that the lowest training cost is not the goal. The goal is a low error on **new** data, which is called generalization.

## Layers

One layer computes $z = \sigma(Wx + b)$. `nn.Linear` is $Wx+b$, and `nn.ReLU` is $\sigma(z)=\max(0,z)$. Without the nonlinearity, many layers together would still be one linear function.

The example uses 24 inputs (12 positions × 2), two hidden layers of 64, and 2 outputs.

## The training loop

```python
prediction = model(x)               # 1. forward pass
loss = loss_function(prediction, y) # 2. how wrong is it
optimizer.zero_grad()               # 3. clear the old gradients
loss.backward()                     # 4. compute the gradients
optimizer.step()                    # 5. update the weights
```

## Vocabulary

- **Epoch:** one pass over all the training data. **Batch:** the samples used in one step.
- **Overfitting:** the training error is low and the test error is high.
- **Validation set:** data used to choose settings. The test set is used only once, at the end.
- **Normalization:** scaling inputs to values near 1, like scaling variables for IPOPT.

## Result of the example

Simulated flights, mean position error 60 s ahead, on a run made on 2026-12-19:

| | Constant velocity | Network |
|---|---|---|
| Straight flight | 161 m | 103 m |
| Turning flight | 6131 m | 167 m |

How to read it:

- The network learned to recognise a turn from the past positions, which the baseline cannot do.
- On straight flight the gain is small. It comes mostly from averaging the noise over 12 positions, while the baseline uses only two.
- **This is an easy problem.** Every turn is already in progress and continues at a constant rate. Real aircraft start and stop turns, so errors will be larger in phase 3.
- A constant-turn-rate baseline would be a fairer opponent on turns. Building it is one of the tasks.

## Tasks

- [ ] Run the example and look at `outputs/phase2_result.png`
- [ ] Change one thing at a time and note the result: learning rate (`1e-2`, `1e-4`), hidden size (8, 256), number of flights (200)
- [ ] Cause overfitting on purpose with 200 flights, and plot the training and test losses together
- [ ] Remove `to_aircraft_frame` and explain what happens
- [ ] Add a constant-turn-rate baseline
- [ ] Remove the `ReLU` layers and explain the result
- [ ] Write the training loop from memory in a new file

## Done when

- [ ] You can explain the five training steps without notes
- [ ] You have a small table with your experiments
- [ ] You have seen overfitting in your own plot

## Check yourself

1. What happens if you forget `optimizer.zero_grad()`?
2. Why is the test set separate?
3. Why does a better training loss not always mean a better model?
