import numpy as np,csv
from PIL import Image,ImageDraw,ImageFont
from pathlib import Path
p=Path('colab/regions')
s=list(csv.DictReader(open(p/'stations.csv')))
a=np.load('colab/raw.npy')[:,:43824]
colors=['#a54c18','#007973','#5046a8']
for j,title in enumerate(['Monitoring regions','PM2.5 station means','PM10 station means']):
 im=Image.new('RGB',(2400,1800),'white');d=ImageDraw.Draw(im)
 def txt(x,y,t,size=30,c='#193348',bold=False,anchor='la'):
    d.text((x,y),str(t),fill=c,font=ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf',size),anchor=anchor)
 txt(90,60,'DELHI    /    HOURLY OBSERVATIONS    •    2019–2023',32,'#007973',True)
 txt(90,125,title,68,bold=True)
 X=lambda x:int(135+(x-76.90)*2950)
 Y=lambda y:int(1550-(y-28.45)*3357)
 for x in np.arange(76.9,77.36,.1):
    d.line((X(x),235,X(x),1560),fill='#d8e1e8',width=2);txt(X(x),1600,f'{x:.1f}° E',25,anchor='mm')
 for y in np.arange(28.5,28.86,.1):
    d.line((130,Y(y),1500,Y(y)),fill='#d8e1e8',width=2);txt(65,Y(y),f'{y:.1f}° N',24,anchor='mm')
 txt(1590,200,'SITE     STATION',26,bold=True);txt(2280,200,'REGION' if not j else 'µg/m³',26,bold=True,anchor='ra')
 vals=np.nanmean(a[:,:,j-1],axis=1)
 for i,row in enumerate(s):
    x,y=X(float(row['longitude'])),Y(float(row['latitude']))
    col=colors[int(row['region'])-1]
    if j:
        u=(vals[i]-min(vals))/np.ptp(vals)
        col=tuple(int(q) for q in np.array([22,124,142])*(1-u)+np.array([174,38,47])*u)
    dx,dy={12:(-39,18),27:(18,51),16:(36,-14),19:(-25,-25),14:(-32,5),3:(27,6),9:(0,0),23:(26,-18),5:(35,20),26:(-17,28),30:(-4,-21),4:(0,18)}.get(i,(0,0))
    d.line((x,y,x+dx,y+dy),fill='#223649',width=3);d.ellipse((x-4,y-4,x+4,y+4),fill='#193348')
    x+=dx;y+=dy
    d.ellipse((x-23,y-23,x+23,y+23),fill=col,outline='white',width=2)
    txt(x,y,f'{i+1:02}',22,'white',True,'mm')
    yy=255+i*40
    txt(1590,yy,f'{i+1:02}',26,col,True)
    txt(1660,yy,row['station']+(' '+row['station_id'] if row['station']=='Pusa' else ''),25)
    txt(2280,yy,'R'+row['region'] if not j else f'{vals[i]:.1f}',26,col,True,'ra')
 d.line((130,1680,425,1680),fill='#193348',width=6);txt(450,1660,'10 km   •   Approximate station coordinates',29)
 txt(90,1730,'CPCB hourly archive   /   Paired observations only   /   Labels offset at close sites   /   Regions describe monitor groups, not administrative boundaries.',26)
 if not j:
    for i,c in enumerate(colors):txt(1040+410*i,1660,['R1   Southwest (4)','R2   North / central (16)','R3   East / south (13)'][i],28,c,True)
 else:txt(1410,1660,f'Teal   {min(vals):.1f}     to     red   {max(vals):.1f} µg/m³',30,bold=True)
 im.save(p/('regions','pm25','pm10')[j]+'.png' if False else p/(('regions','pm25','pm10')[j]+'.png'),dpi=(300,300))
 if not j:im.resize((780,585)).save(p/'preview.png')
