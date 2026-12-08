#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 23:34:41 2026

@author: emre
"""



class Value:
    
    def __init__(self,data,label='',grad=0.0,children=()):
        self.data = data
        self.label = label
        self.grad = 0.0
        self.children = children
        self._prev = set(children) # bunu da tek tek dolaştığımız için prevde var mı yok mu diye baktığımız için kullanıyoruz 
        #birden çok kere aynı değişken kullanılırsa diye 
        self._backward = lambda:None
        
    def __repr__(self):
        return f"Value={self.data}"
    
    def __add__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data + other.data,children = (self,other))
        
        def _backward():
            self.grad += 1.0 * out.grad
            other.grad += 1.0 * out.grad 
        
        out._backward = _backward
        return out
    
    def __mul__(self,other):
        other = other if isinstance(other, Value) else Value(other)
        out = Value(self.data * other.data,children = (self,other))
        def _backward():
            self.grad += other.data * out.grad
            other.grad += self.data * out.grad 
        
        out._backward = _backward
        return out
    
    def __pow__(self,other):
        assert isinstance(other, (int,float))    
        out = Value(self.data**other,children = (self,))
        
        def _backward():
            self.grad += other * self.data**(other - 1) * out.grad
        
        out._backward = _backward
        return out
    
    def __neg__(self):
        return self * -1 
    
    def __sub__(self,other):
        return self + (-other)
    
    def __truediv__(self,other):
        return self * other**-1
    
    def __rmul__(self,other):
        return self * other
    
    def __radd__(self,other):
        return self + other
    
    def backward(self):
        
        visited = set()
        topo = []
        def build_topo(v):
        
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        
        build_topo(self) # burda bunu oluşturmak zorundayız fonksiyon yoksa çağrılmıyor
        self.grad = 1.0 
        for i in reversed(topo):
            i._backward()
        

# bu bizim L fonksiyonumuz L bizim outputumuz 

'''
a = Value(2.0,label = 'a')
z = 2 * a  # rmul kurtarıyor
b = Value(-3.0,label = 'b')
c = Value(10.0,label = 'c')
e = a*b
print(e.children)
e.label = 'e'
d = e+c ; d.label = 'd'
f = Value(-2.0, label = 'f')
L = d*f; L.label = 'L'
'''
"""
print(L)"""

# Soru şu a'yı h (çok küçük bir sayı) kadar değiştirirsek L ne kadar etkilenir = dL/da = dL/dd * dd/de* de/da ((h->0 (L(a+h)-L(a)))/h

h = 0.001

a = Value(2.0,label = 'a')

b = Value(-3.0,label = 'b')
c = Value(10.0 + h,label = 'c')
e = a*b
e.label = 'e'
d = e+c ; d.label = 'd'
f = Value(-2.0, label = 'f')
L1 = d*f; L1.label = 'L1'

'''
c.grad =((L1-L)/h).data

print(a.data)
print((L1-L)/h)
print(a.grad)


c.grad =((L1-L)/h).data
print(c.grad)
'''

# gradları elle hesaplayabiliyoruz bu şekilde türevin tanımından
#gradları otomatik hesaplayabilmemiz için bize kimin kimden oluştuğu bilgisi lazım 
#gradların sıraya koyulması lazım bu da topolojik olmalı 

#değişkenler ezildiği için L kullanamıyoruz L1 kullanmamız lazım
        

L1.backward()
    
    

#print(b.grad)

    







