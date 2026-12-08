#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Dec  6 13:55:02 2026

@author: emre
"""
import math

class Value :
         
# ana fonksiyon hep böyle tanımlanır, def __init__(self) olarak sonra özelliklerini tanımlarsın

    def __init__(self,data, _children=() , _op = '' , label = ''): 
        
     self.data = data
     self._children = _children
     self._op = _op
     self.label = label
     self.grad = 0.0 # her oluşturduğumuzda 0 olacak sonra fonksiyonlarla bu attribute'a değer atayacağız 
     self._prev = set(_children) # set her öğeden bi tane tutar 
     self._backward = lambda: None # lambda --> tek satırlık isimsiz hiçbişey yapmayan fonksiyon atama yolu

# bu print fonksiyonunun nasıl çalışacağını belirler return istediğin yanıt onu döndürmeye yeter
    def __repr__(self):
     return f"Value(data={self.data})" #bu f string stringin içine değişken yazmak için kullanılır değişken olan kısım { } içine alınmalıdır 

#[i.label for i in self._children] children tuple'ı içindeki i'lerin labellarından bir List üretiyor biz de gidip onu yazıyoruz    


# gradların hepsini +='e çevirdik çünkü bir variable birden fazla kullanıldığında set edildiği için overwrite oluyordu
    def __add__(self,other):   # + operasyonu hep __add__ ile tanımlanır adını değiştirirsen algılayamaz
    
   #other şuanda herhangi bir şey olabilir sen içerde belirlersin bunu
   
        other = other if isinstance(other, Value) else Value(other) #other Value objeyse aynı kalsın değilse (sayıdır) çevir
    
        out = Value(self.data + other.data , (self,other) , '+' )
        def _backward ():
         self.grad += 1.0 * out.grad # toplamada self.data hep 1 çıkar (chain rule = self.grad * out.grad)
         other.grad += 1.0 * out.grad
         
        out._backward = _backward   
        return out 

    def __radd__(self,other): # bu da aynı mantık kurtarma fonksiyonu 1 + a 
        return self + other
    
    def __neg__(self):    # negatifleştirme fonksiyonu
        return self * -1 
      
    def __sub__(self,other):  # + zaten tanımlı olduğu için aynı şeyleri yazmaya gerek yok
        return self + (-other)
    
    def __pow__(self,other):
        assert isinstance( other,(int,float) ) # int ya da float olmayı zorunlu kılar
        out = Value(self.data**other,(self,), _op='**')
        
        def _backward():
            self.grad += other * self.data ** (other - 1) * out.grad
        out._backward = _backward
        return out 
    
    def __mul__(self,other):
     other = other if isinstance( other, Value) else Value(other)
     out = Value(self.data * other.data ,(self,other), '*' )
     def _backward():
         self.grad += other.data * out.grad # Çarpmada katsayı kalır o da diğerinin datası out.grad --> chain rule 
         other.grad += self.data * out.grad 
         
    
     out._backward = _backward # attributelara fonksiyon atayabiliyoruz yani bunun o attribute'u = bu fonksiyon diyoruz ve çağırabiliyoruz o attribute için
     return out
 
    def __rmul__(self,other): # __mul__(selfi Value beklediği için hata verir (2 * a ) bu da kurtarma fonksiyonu gibi)
        return self * other
 
    def __truediv__(self,other):
        return self * (other**-1)
         
 
    def tanh(self): # nöron activation function     children olarak içeri gireni ekliyoruz
        x = self.data
        t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1) # tanh değeri
        out = Value(t , (self,), 'tanh') 
        def _backward():
            self.grad += (1 - t**2) * out.grad  # derivative'ıne baktık self.grad = 1-t**2
        out._backward = _backward
        return out    
    
    def backward(self):
        visited = set()
        topo = []
        def build_topo(v): # topolojik sıralama yapılır backward için (sıralı olması gerekiyor) ama bunda ilk en son yazılı olur
            if v not in visited:
                visited.add(v)
                for child in v._prev:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        
        self.grad = 1.0
        for node in reversed(topo):
            node._backward()
    
    
# exponential fonksiyonu X value objectinin exponentiali yeni bir value object 
    def exp(self):
        x = self.data
        out = Value(math.exp(x),(self,),'exp')
        
        def _backward():
            self.grad += out.data * out.grad # self.grad = e^x = out.data
        return out
    
    
    
    
a = Value(1,label ='a')   # burda yaratırken hangi özellikleri vereceğini seçerek atıyosun Valeu(5,,'a') gibi bir kullanım yok
b = Value(0.2,label = 'b')

c = 2 * a  # bunu def __add__ ile tanımlamazsan aşağıdaki erroru atar çünkü py iki VALUE objesiyle ne yapacağını bilmiyor
#print(c)
'''
TypeError                                 Traceback (most recent call last)
File ~/Desktop/Projects/Shift Scheduling (MGROS)/untitled0.py:24 
     21 a = Value(5)
     22 b = Value(4.1)
---> 24 a+b
     25 print(a)

TypeError: unsupported operand type(s) for +: 'Value' and 'Value' 
'''
'''
c.label = 'c'
f = Value(0.5,label = 'f')
d = f + c  # aynı şekilde bunu da __mul__ ile tanımlamazsan ne yapacağını bilmiyor 
d.label = 'd'
o = d.tanh()
'''
c.label = 'c'
f = Value(0.5,label = 'f')
d = f + c
d.label = 'd'     

e = (d*2).exp()
o = (e - 1) / (e + 1)
o.label = 'o'
o.backward()
#print(f.grad)
    
# ilk (a,b) yazılı olduğu için reversed kullanıyoruz. Çünkü gradlar o>d>c>b>a bu sırayla hesaplanmalı
# (o>d>c>a>b de doğrudur)

#o.backward()

#for i in reversed(topo): # böylece o'ya etki eden her şeyin ne kadar etki ettiğini hesaplamış oluruz(gradların tümü)
#  i._backward()    


#for i in reversed(topo) :
#    print(i.grad)

#o._backward() # tanımladığımız attribute o fonksiyonu çağırıyor o için tanhd olduğu için d.grad hesaplandı
#print(a.grad)
c.grad = 2.0
#c._backward()
#print(a.grad)
