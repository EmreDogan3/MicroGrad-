#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 13:55:18 2026

@author: emre
"""

from rewrite_engine import Value
import random

class Neuron:
    
    def __init__(self,nin):
        self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1, 1))
        
    def __call__(self,x):
        total = sum(wi*xi for wi , xi in zip(self.w , x)) + self.b
        act = total.tanh()
        return act # nörondan çıkan sonuç
    
    def parameters(self):
        return self.w + [self.b]

class Layer:
    
    def __init__(self,nin,nout):
        self.neurons = [Neuron(nin) for i in range(nout)]
        
    def __call__(self,x):
        if len(self.neurons) == 1:
            return self.neurons[0](x)
        else:
            return [i(x) for i in self.neurons]
    
    def parameters(self):
        return [ k for i in self.neurons for k in i.parameters() ]
    
    
class MLP:
    
    def __init__(self,nin,nouts):
        liste = [nin] + nouts
        self.layers = [Layer(liste[i],liste[i+1]) for i in range(len(nouts))]
        
    def __call__(self,x):
        for i in self.layers:
            x = i(x)
        return x
    
    def parameters(self):
        return [k for i in self.layers for k in i.parameters()]
    
    
x = [2.0,-1.0,0.5]

f = MLP(3,[4,4,1])

print ((f(x)))

ds = [1.0]

loss = (f(x) - ds[0])**2 
print(loss)


#zero grad function
def zero_grad(parameters):
    for p in parameters:
        p.grad = 0.0

for i in range(20):
    
    loss = (f(x) - ds[0])**2 
    zero_grad(f.parameters())
    loss.backward()
    
    for p in f.parameters():
        p.data += -0.1 * p.grad
        
    

    
    print(i,loss)
    
    
    
    


