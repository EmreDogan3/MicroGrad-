#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec  8 13:23:09 2026

@author: emre
"""

import math

class Value:
    
    def __init__(self,data,grad=0.0,children=()):
        self.data = data
        self.grad = 0.0
        self._prev = set(children)
        self._backward= lambda: None


    def __repr__(self):
        return f"Value= {self.data}"
    
    def __add__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data,children=(self,other)) 
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad
        
        out._backward = _backward
        return out
    
    def __mul__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data,children=(self,other)) 
        
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad
        
        out._backward = _backward
        return out
    
    def __pow__(self,other):
        assert isinstance(other, (int,float))
        out = Value(self.data**other,children=(self,))
        def _backward():
            self.grad += (other * self.data**(other-1)) * out.grad
        
        out._backward = _backward
        return out
    
    def backward(self):
        topo = []
        visited = set()
        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for i in v._prev:
                    build_topo(i)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for i in reversed(topo):
            i._backward()
    
    def tanh(self):
        e = math.exp(self.data*2)
        t = (e-1)/(e+1)
        out = Value(t,children= (self,))
        def _backward():
            self.grad = (1 - (t)**2 )* out.grad
        
        out._backward = _backward
        return out
    
    def __truediv__(self,other):
        return self * (other**(-1))
                    
    def __radd__(self,other):
        return self+other
    
    def __rmull__(self,other):
        return self * other
    
    def __neg__(self):
        return self * (-1)
    
    def __sub__(self,other):
        return self + (-other)
    
    def __rsub__(self,other):
        return other + (-self)


'''
a = Value(1)
b = Value(2)
c = a*b
d = c*b
e = Value(2)
p = e - d

print(p.tanh())

p.grad = 1.0
p.backward()
print(c.grad)
'''

























