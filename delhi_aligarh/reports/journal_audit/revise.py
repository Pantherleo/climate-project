from pathlib import Path
import pandas as pd,numpy as np
from docx import Document
from docx.shared import Inches
from PIL import Image,ImageDraw,ImageFont
from zipfile import ZipFile
o=Path('reports/journal_audit')
x=pd.read_csv('reports/aligarh_512/audit.csv',parse_dates=['date'])
for j in range(2):
 im=Image.new('RGB',(2100,870),'white');g=ImageDraw.Draw(im)
 def label(x,y,t):g.text((x,y),t,font=ImageFont.truetype('arial.ttf',41),fill='#183348',anchor='mm')
 label(230,50,'SO2 (µg/m³)');label(880,50,'Residential');label(1500,50,'Commercial')
 for k,site in enumerate(['R','C']):
  b=x[x.station==site].sort_values('date')
  vals=b[['SO2','SO2_max'][j]]
  for v in range(0,61,20):
   y=735-v*10;label(105,y,str(v));g.line((175,y,2050,y),'#ccddee',3)
  assert vals.max()<=60
  prev=None
  for t,v in zip(b.date,vals):
   pt=(180+(t-pd.Timestamp('2021-01-01')).days*1.7,735-v*10)
   c=['#075f99','#b44716'][k]
   if prev and (t-last).days<=40:g.line((prev,pt),c,4)
   g.ellipse((pt[0]-6,pt[1]-6,pt[0]+6,pt[1]+6),c)
   prev=pt;last=t
  g.line((640+620*k,50,750+620*k,50),c,9)
 for i in range(6):label(180+i*310,810,['Jan','Jul'][i%2]+' '+str(2021+i//2))
 im.save(o/f'fig{11+j}.png')
d=Document('manuscript/Delhi_Aligarh_CPCB_Heatmap.docx');p=d.paragraphs
for i in [237,240]:
 shape=p[i]._p.xpath('.//a:blip')[0]
 d.part.related_parts[shape.get('{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed')]._blob=(o/f'fig{11+(i==240)}.png').read_bytes()
 for e in p[i]._p.xpath('.//wp:extent|.//a:xfrm/a:ext'):e.set('cy',str(round(int(e.get('cx'))*870/2100)))
def sub(i,a,b):
 for r in p[i].runs:
  if a in r.text:r.text=r.text.replace(a,b)
def add(i,t):p[i].insert_paragraph_before(t,style='Normal')
sub(9,'At the following midnight','For the single hourly reading at the next midnight, 24 h ahead,')
sub(9,'the Aligarh two-site ensemble','the retrospectively refitted Aligarh two-site ensemble')
sub(9,'512 station-days','512 station-days')
sub(9,'Persistence outperformed','Twelve October 2022 gas profiles repeated earlier readings and require source confirmation. Persistence outperformed')
sub(21,'The earlier 275-observation Aligarh notebook is reported separately in Table 10.','')
sub(32,'We ranked 46 sites','The candidate inventory comprised 36 CPCB archive sites, nine OpenAQ sites and one site with both sources. We ranked 46 sites')
d.tables[1].cell(3,1).text='Next hourly concentration and the single hourly value at the following midnight (24 h ahead)'
add(47,'Delhi leads refer to hourly time labels in IST. At origin t we assumed the reading labelled t was available and predicted the value at t + 1 h or, for midnight origins, t + 24 h. Operational lead depends on the interval labelling convention and reporting delay. The citywide target represents the monitored network. The contribution of each reporting site varies with regional availability.')
add(138,'On the 2,125 dates with all eight daily means, the PM₂.₅–PM₁₀ correlation was 0.927. Even on a shared date, the hours contributing to each daily mean may differ. PM₂.₅ forms part of PM₁₀, and the two fractions were selected on the basis of particle size and monitoring coverage before interpreting the correlations.')
add(232,'High concentrations and threshold crossings')
add(232,'We applied the training P90 thresholds to both forecasts and observations on eligible test dates (exploratory analysis). At one hour, E8 identified 795 of 854 high PM₂.₅ hours and 708 of 819 high PM₁₀ hours, with 44 and 90 false alarms. Persistence identified 760 and 677, with 94 and 143 false alarms, respectively. When the preceding hour was below P90 and the target reached P90 or higher, E8 anticipated 63 of 94 PM₂.₅ crossings (67.0%) and 57 of 142 PM₁₀ crossings (40.1%). Continued high concentrations therefore account for much of the observed detection rate.')
add(232,'At the next midnight, E8 and persistence each identified 40 of 59 high PM₂.₅ values, with 16 and 19 false alarms, respectively. For PM₁₀, E1 detected 26 of 61 high values and raised 12 false alarms. Persistence detected 32 and raised 31 false alarms. Lower RMSE thus coincided with more missed high PM₁₀ values. These estimates describe individual time points under assumed immediate data availability. A prospective warning evaluation would require measured reporting delays and a separate evaluation period.')
add(259,'The annual sheets define a sampling day from 06:00 to 06:00 the following morning. We used the recorded date as the sample label and assumed that the preceding result was available before the next sampling period. Laboratory turnaround was unknown. Prophet additionally required the scheduled target date. During testing, successive dates were 3–24 days apart for R and the paired mean and 3–7 days apart for C. The oldest of 14 inputs preceded the paired target by 50–81 days. The longest historical gap was 96 days. A seasonal period of seven in Holt–Winters denotes seven samples. The workbook supplied PM₁₀, SO₂ and NO₂, making PM₁₀ the common pollutant across cities.')
add(259,'A comparison of the six SO₂ and six NO₂ readings per station-day identified 12 exact matches across distinct dates. Seven later records were residential and five commercial, all in October 2022. Two matches crossed sites. The PM₁₀ profiles differed. One repeated profile occurred on the inferred residential date of 19 October 2022. The workbook confirms the repeated entries. Their origin requires verification against the field registers. We retained the observations in the primary analysis.')
add(279,'We repeated the validation scoring after withholding later matching gas targets from October 2022. This left 100 residential, 102 commercial and 97 paired dates per gas. ARIMA retained the lowest individual validation RMSE for all six gas series. For paired SO₂ its RMSE changed from 2.191 to 2.193 µg m⁻³ and for paired NO₂ from 2.631 to 2.617 µg m⁻³. The flagged records preceded the test period and contributed to subsequent lag histories, fitted parameters and calibration. This sensitivity analysis measures their influence on scoring alone.')
add(310,'The repeated gas profiles and the changing commercial locations limit interpretation of Aligarh estimates. Figure 3 provides geographical context only. The mapped Aya Nagar position also requires coordinate confirmation. The October records may affect estimates even after excluding their validation targets. Results for Aligarh apply to sampled periods under assumed availability of previous results.')
sub(309,'The 275-observation notebook has additional limitations described in Table 10.','')
sub(293,'BiLSTM and CNN–LSTM gave the lowest individual RMSEs','validation selected BiLSTM and CNN–LSTM')
sub(311,'Four findings emerge.','Four findings emerge.')
for r in d.tables[23].rows:
 if 'notebook' in r.cells[0].text:r._tr.getparent().remove(r._tr)
d.tables[19].cell(0,6).text='Pooled − original (95% interval)'
for i in [246,247,248,249,250,251,252,253,254]:
 d._element.body.append(p[i]._p) if False else d._element.body.insert(-1,p[i]._p)
d.tables[15]._tbl.getparent().remove(d.tables[15]._tbl) if False else None
p[249]._p.addnext(d.tables[15]._tbl)
h=p[246].insert_paragraph_before('Supplementary note. Earlier Aligarh notebook',style='Heading 2');h.paragraph_format.page_break_before=True
dest=Path('manuscript/Delhi_Aligarh_Reviewer_Revised.docx')
d.save(dest)
with ZipFile(dest) as z:assert not z.testzip() and b'w:highlight' not in z.read('word/document.xml')
print(len(Document(dest).tables))
