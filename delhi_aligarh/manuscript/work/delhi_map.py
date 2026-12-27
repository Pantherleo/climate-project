from pathlib import Path
import struct,numpy as np,csv
from PIL import Image,ImageDraw,ImageFont
from zipfile import ZipFile
from io import BytesIO
w=Path('manuscript/work')
b=(w/'Admin2.dbf').read_bytes()
f=open(w/'Admin2.shp','rb');f.seek(100)
states={}
for i in range(36):
 n=b[66+51*i:116+51*i].decode().strip()
 _,size=struct.unpack('>ii',f.read(8));v=f.read(size*2)
 k,l=struct.unpack_from('<ii',v,36)
 states[n]=np.split(np.frombuffer(v,'<f8',2*l,44+4*k).reshape(-1,2),np.frombuffer(v,'<i4',k,44)[1:])
print([n for n in states if 'delhi' in n.lower()])
delhi=next(a for n,a in states.items() if 'delhi' in n.lower())
print(np.vstack(delhi).min(0),np.vstack(delhi).max(0))
s=list(csv.DictReader(open('colab/regions/stations.csv')))
ink='#192f40';cols=['#9b4409','#006d68','#584299']; pale=['#fbd5ab','#afe1d9','#d6cef4']
im=Image.new('RGB',(3000,2250),'white');d=ImageDraw.Draw(im)
def label(x,y,t,size=35,c=ink,b=False,a='lm'):
 d.text((x,y),t,font=ImageFont.truetype('arialbd.ttf' if b else 'arial.ttf',size),fill=c,anchor=a)
def xy(x,y):return (round(1000+(x-77.095)*3530),round(1100+(28.645-y)*4020))
points=[xy(float(r['longitude']),float(r['latitude'])) for r in s]
W,H=1980,2130
mask=Image.new('L',(W,H));md=ImageDraw.Draw(mask)
for poly in delhi:md.polygon([xy(*q) for q in poly],255)
Y,X=np.ogrid[:H,:W];dist=np.full((H,W),10**9);regions=np.zeros((H,W),np.uint8)
for i,(x,y) in enumerate(points):
 z=(X-x)**2+(Y-y)**2
 regions[z<dist]=int(s[i]['region'])
 np.minimum(dist,z,out=dist)
 if not mask.getpixel((x,y)):print('outside',i+1)
for j,c in enumerate(pale,1):im.paste(c,(0,0,W,H),Image.fromarray((regions==j).astype('uint8')*np.asarray(mask)))
for poly in delhi:d.line([xy(*q) for q in poly],ink,6)
label(35,55,'(a)  National Capital Territory of Delhi',51,b=True)
label(2030,55,'(b)  Monitoring stations',51,b=True)
d.line((2000,25,2000,2150),'#8b9daa',3)
for i,(x,y) in enumerate(points,1):
 dx,dy={22:(-82,8),13:(-22,-37),28:(-32,40),17:(21,13),20:(-16,-8),23:(8,12),15:(-24,-18),4:(25,15),29:(-18,-8),1:(8,6),24:(22,-3),6:(3,15),5:(-3,12),31:(6,-9)}.get(i,(0,0))
 c=cols[int(s[i-1]['region'])-1]
 if dx or dy:
  d.line((x,y,x+dx,y+dy),ink,4);d.ellipse((x-6,y-6,x+6,y+6),ink)
 x+=dx;y+=dy
 d.ellipse((x-33,y-33,x+33,y+33),c,'white',3);label(x,y,'%02d'%i,32,'white',True,'mm')
y=135
for j,title in enumerate(['R1   Southwest (4)','R2   North / central (16)','R3   East / south (13)'],1):
 c=cols[j-1];d.rectangle((2030,y-32,2990,y+34),pale[j-1]);label(2050,y,title,41,c,True);y+=66
 for i,r in enumerate(s,1):
  if int(r['region'])!=j:continue
  name=r['station']
  if name=='Pusa':name+= ' (DPCC)' if i==13 else ' (IITM)'
  label(2060,y,'%02d'%i,38,c,True);label(2140,y,name,39);y+=54
 y+=25
label(1860,190,'N',44,b=True,a='mm');d.polygon([(1860,235),(1827,366),(1860,337),(1893,366)],ink)
for j in range(3):
 x=270+j*181;label(x,1980,str(j*5),36,a='mm')
 if j<2:d.rectangle((x,2015,x+181,2039),ink if not j else 'white',ink,4)
label(680,1980,'km',36)
base=im;im=Image.new('RGB',base.size,'white');d=ImageDraw.Draw(im)
d.rectangle((30,1480,606,2130),'white','#9aabb5',3)
for n,parts in states.items():
 for q in parts:
  if len(q)<8:continue
  a=[(int(50+(x-68)*17),int(1540+(37.5-y)*17)) for x,y in q[::max(1,len(q)//1200)]]
  d.polygon(a,'#e5ebee','#82949f')
x,y=205,1690
d.ellipse((x-11,y-11,x+11,y+11),'#a32816');d.line((x,y,335,1600),'#a32816',3);label(345,1595,'Delhi',46,'#a32816',True)
label(255,1860,'INDIA',39,b=True,a='mm')
base.paste(im.crop((30,1480,607,2131)).resize((399,450)),(35,112));im=base;d=ImageDraw.Draw(im)
d.line((30,2160,2980,2160),'#82949f',2)
label(35,2205,'Boundaries adapted from DataMeet Community Maps (CC BY 2.5 India)     •     Approximate station locations     •     Shading indicates nearest-station groups',34)
im.save(w/'Delhi_regions.png',dpi=(450,450));im.resize((1000,750),Image.Resampling.LANCZOS).save(w/'mapcheck.png')
