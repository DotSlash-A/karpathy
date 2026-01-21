"""
micrograd: A tiny autograd engine

This is a minimal implementation of automatic differentiation (autograd).
It demonstrates how neural networks compute gradients through backpropagation.

Based on Andrej Karpathy's micrograd: https://github.com/karpathy/micrograd
"""

import math


class Value:
    """
    A scalar value with automatic gradient computation.
    
    This class represents a node in a computational graph. It stores:
    - data: the actual scalar value
    - grad: the gradient (derivative) with respect to the output
    - _backward: function to compute gradients during backprop
    - _prev: set of child nodes (inputs to the operation)
    - _op: string describing the operation that created this value
    """
    
    def __init__(self, data, _children=(), _op=''):
        self.data = data
        self.grad = 0.0
        self._backward = lambda: None  # Function to compute gradients
        self._prev = set(_children)
        self._op = _op  # Operation that created this value
    
    def __add__(self, other):
        """Addition: self + other"""
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data, (self, other), '+')
        
        def _backward():
            # Gradient flows to both inputs
            self.grad += out.grad
            other.grad += out.grad
        out._backward = _backward
        
        return out
    
    def __mul__(self, other):
        """Multiplication: self * other"""
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data, (self, other), '*')
        
        def _backward():
            # Product rule: d/dx(x*y) = y, d/dy(x*y) = x
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        out._backward = _backward
        
        return out
    
    def __pow__(self, other):
        """Power: self ** other (where other is a constant)"""
        assert isinstance(other, (int, float)), "only supporting int/float powers"
        out = Value(self.data ** other, (self,), f'**{other}')
        
        def _backward():
            # Power rule: d/dx(x^n) = n * x^(n-1)
            self.grad += (other * (self.data ** (other - 1))) * out.grad
        out._backward = _backward
        
        return out
    
    def __rmul__(self, other):
        """Right multiplication: other * self (for cases like 2 * x)"""
        return self * other
    
    def __radd__(self, other):
        """Right addition: other + self (for cases like 2 + x)"""
        return self + other
    
    def __neg__(self):
        """Negation: -self"""
        return self * -1
    
    def __sub__(self, other):
        """Subtraction: self - other"""
        return self + (-other)
    
    def __rsub__(self, other):
        """Right subtraction: other - self"""
        return (-self) + other
    
    def __truediv__(self, other):
        """Division: self / other"""
        return self * (other ** -1) if isinstance(other, Value) else self * (other ** -1)
    
    def __rtruediv__(self, other):
        """Right division: other / self"""
        return (self ** -1) * other
    
    def tanh(self):
        """Hyperbolic tangent activation function"""
        x = self.data
        t = (math.exp(2 * x) - 1) / (math.exp(2 * x) + 1)
        out = Value(t, (self,), 'tanh')
        
        def _backward():
            # Derivative of tanh: d/dx tanh(x) = 1 - tanh(x)^2
            self.grad += (1 - t ** 2) * out.grad
        out._backward = _backward
        
        return out
    
    def exp(self):
        """Exponential: e^self"""
        out = Value(math.exp(self.data), (self,), 'exp')
        
        def _backward():
            # Derivative of exp: d/dx e^x = e^x
            self.grad += out.data * out.grad
        out._backward = _backward
        
        return out
    
    def relu(self):
        """Rectified Linear Unit activation function"""
        out = Value(0 if self.data < 0 else self.data, (self,), 'ReLU')
        
        def _backward():
            # Derivative of ReLU: 0 if x < 0, else 1
            self.grad += (out.data > 0) * out.grad
        out._backward = _backward
        
        return out
    
    def backward(self):
        """Backpropagate gradients through the computational graph"""
        # Topological sort: build a list of all nodes in order
        topo = []
        visited = set()
        
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self)
        
        # Initialize gradient of output to 1.0
        self.grad = 1.0
        
        # Backpropagate in reverse topological order
        for node in reversed(topo):
            node._backward()
    
    def __repr__(self):
        return f"Value(data={self.data:.4f}, grad={self.grad:.4f})"


# Neural network building blocks

class Neuron:
    """A single neuron in a neural network layer"""
    
    def __init__(self, nin):
        """
        nin: number of inputs to this neuron
        """
        # Initialize weights randomly (small values)
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(0)  # Bias
    
    def __call__(self, x):
        """Forward pass: w * x + b"""
        act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
        return act.tanh()  # Apply activation
    
    def parameters(self):
        """Return all parameters (weights and bias)"""
        return self.w + [self.b]


class Layer:
    """A layer of neurons"""
    
    def __init__(self, nin, nout):
        """
        nin: number of inputs
        nout: number of neurons (outputs)
        """
        self.neurons = [Neuron(nin) for _ in range(nout)]
    
    def __call__(self, x):
        """Forward pass through the layer"""
        outs = [n(x) for n in self.neurons]
        return outs[0] if len(outs) == 1 else outs
    
    def parameters(self):
        """Return all parameters in this layer"""
        return [p for neuron in self.neurons for p in neuron.parameters()]


class MLP:
    """Multi-Layer Perceptron (feedforward neural network)"""
    
    def __init__(self, nin, nouts):
        """
        nin: number of inputs
        nouts: list of number of neurons in each layer
        """
        sz = [nin] + nouts
        self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))]
    
    def __call__(self, x):
        """Forward pass through the entire network"""
        for layer in self.layers:
            x = layer(x)
        return x
    
    def parameters(self):
        """Return all parameters in the network"""
        return [p for layer in self.layers for p in layer.parameters()]


# Import random for weight initialization
import random

