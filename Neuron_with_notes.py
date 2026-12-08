#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Dec  7 16:47:30 2026

@author: emre
"""
from engine_with_notes import Value
import random

class Neuron:
    
    def __init__(self,nin):
        # -1 1 arası değer alan value objelerinden bir liste oluşturur
        self.w = [Value(random.uniform(-1,1)) for _ in range(nin)]
        self.b = Value(random.uniform(-1,1))
        
    def __call__(self,x):
        # w * x + b
        # elimizde x ler var wler var ikisi de liste  
        sum((wi*xi for wi,xi in zip(self.w,x))) # sum wixi 
        # zip iki listenin denk gelen elemanlarını tuple yapar xi,wi diye okursan ilk tuple'ın x ve w si onlara atanır
        # 2 olmak zorunda değil ama en kısa listede durur uzunlar dikkate alınmaz
        act = sum((wi*xi for wi,xi in zip(self.w,x)),self.b) # sum wixi + b
        # sum fonksiyonu start diye bi parametre de alır o yüzden
        out = act.tanh()
icgrom        return out
    
    def parameters(self):
        return self.w + [self.b] # bütün ağırlıklarını ve biası bir listede birleştirdik
    
x = [2.0,3.0]

'''
n = Neuron(2) # 2 inputlu bir neuron oluşturur
n(x)  # call fonksiyonunu çağırır böyle isimsiz çağrılar py
print(n(x))
'''

# tek bir nöronu oluşturmayı öğrendik bunlardan katmanlar yaratabilmeliyiz

class Layer:
    
    # aynı katmandaki nöronların dimensionı da aynı olmalı mı? nin sayıysa evet
    def __init__(self,nin,nout ):
        self.neurons = [ Neuron(nin) for _ in range(nout)]
    
    def __call__(self,x):
        outs = [i(x) for i in self.neurons] # her nöron için call atılmalı aynı inputla çünkü input = x --> 1 tane
        if len(outs) == 1:
            return outs[0]
        else:
            return outs # her nöronun çıktısı yazıldı listeyle dönüldü
        
    def parameters(self):
        # her nöronun her weightini almak istiyoruz i.parameters() nöronun bütün weightleri biasları list içine döner
        return [para for i in self.neurons for para in i.parameters()] # para tek tek w1 w2 w3 bias oluyor ekleniyor

"""
neurons = Layer(2,4) # 2 inputlu 4 tane neuron oluşturur
neurons(x)  # call fonksiyonunu çağırır böyle isimsiz çağrılar py
# nöron 1 için hesapladı yazdı 2 için hesapladı yazdı ---> 4e kadar hesapla yaz listeye kaydet
print(neurons(x))       
"""

class MLP:
    
    def __init__(self,nin,nouts):
        layer_list = [nin] + nouts # listeye ilk girdiyi ekledik çünkü girdi çıktı girdi çıktı şeklinde ilerliyor
        # bir önceki katmanın çıktı sayısı bir sonrakinin girdi sayısı oluyor
        self.layers = [Layer(layer_list[i],layer_list[i + 1]) for i in range(len(nouts))]
        # uzunluğu kadar ve 0-1-2 diye gitsin diye range(len) kullanıldı

    def __call__(self,x):
        for i in self.layers:
            x = i(x) # x ilk başta girdi sonra outs olarak değer alıp duruyor ta ki y,1 katmanı gelene kadar orda
            # tek değer dönüldüğü için sonuca ulaşmış oluyoruz
        return x
    
    def parameters(self):
        
        # bu da MLP deki  her layer için çağrı yapar 
        return [layer for i in self.layers for layer in i.parameters()]
        
        # x yukarıda tanımlı her zaman 1 start inputu gerekir 
m = MLP(3,[4,3,1])
m(x)
print(m(x))

xs = [
      [2.0, 3.0 , -1.0],
      [1.0,-1.0,0.5]]

ys = [1.0,-1.0] # desired targets
'''
ypred = [m(x) for i in xs] # sonuçlar buraya atandı 2 farklı inputla aynı model runlandı

print(ypred) # 2 sonuç printlendi

#elimizde modelden çıkan sonuç var bir de istediğimiz sonuç var 
# aradaki farkı hesaplayıp bu çıktıda hangi nöronların hangi wieghtleri etkili olmuş görebiliriz 
# çünkü ürettiğimiz her şey Value objectli ve o işlemler base alınarak yapıldı 
#2 value objesini çarptık mesela neuron def call
# sırasında aradaki farkı alıp errorunu hesaplayacağız total farka da loss diyeceğiz

loss = sum((pout - target)**2 for target,pout in zip(ys,ypred)) # hedef-çıkan eşleşmesi yapıldı farklar hepsi
# için hesaplanıp toplandı

loss.backward() # son farkın errorunu backward yapıp hepsinin gradını ne var ne yok hesapladık

#ilk katmanın ,ilk nöronunun ilk ağırlığını aldık etkisini ölçtük 
print(m.layers[0].neurons[0].w[0].grad) # bunun etkisi bu lossa bu kadarmış

print(m.parameters())
print(len(m.parameters()))
  '''

# buradaki point şu : gradları ve weightleri elimizde bu weightleri türev ışığında arttırıp azaltıyoruz
#(türev -yse data artacak +ysa azalacak şekilde ) çünkü amaç lossu azaltmak bir şeyin türevi negatifse 
# o o değeri azaltıyor demektir o yüzden de onun ağırlığını arttırırsak loss functionu azaltmış oluruz
'''
for p in m.parameters():
    p.data += -0.01 * p.grad
'''    
# burada türevi + olanlar onu arttırırsak lossu arttırıyor demek - olan onu arttırırsak azaltıyor demek biz de azaltmak istiyoruz
# ama önemli olan bir şey daha var burada desired targets çok önemli buradakiler random sayılar
# burada 0.01 seçtik yavaş artıyor loss da yavaş düşüyor eğer çok hızlı arttırırsak overstep edip loss functionı daha da büyütebiliriz
# 2 dağ var biz arasına inmek istiyoruz ama step çok büyükse karşı dağa sıçrıyoruz ve hep orayı tırmanıyoruz

# türevin söylediği şey bu değer arttığında loss nasıl hareket ediyor 

# k kadar grad hesabı + weight ayarı yapıyoruz (Gradient Descent)
for k in range(20):
    
#çıkan sonuçlar listesi
    ypred = [m(x) for x in xs]
    
    # çıkan sonuçları desiredla karşılaştırıp errorlarını aldık
    loss = sum((pout - target)**2  for target,pout in zip(ys,ypred))
    
    # gradientları sıfırlamamız lazım eskisinden kalanlar hep kalır datalar değişse de
    for p in m.parameters():
        p.grad = 0.0
        
    loss.backward() # yeni değerlerle grad hesabı
    
    for p in m.parameters():
        p.data += -0.5 * p.grad
    
    print(k,loss)








