from PIL import Image
from pathlib import Path
d=Path('reports/runs/delhi_local/7a1507667c67/figures')
sheet=Image.new('RGB',(1040,1280),'white')
for i,p in enumerate(sorted(d.glob('*.png'))):
 sheet.paste(Image.open(p).resize((520,320)),(520*(i%2),320*(i//2)))
sheet.save(d/'preview.jpg')

