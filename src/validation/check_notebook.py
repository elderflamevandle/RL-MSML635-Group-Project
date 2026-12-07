"""Execute the notebook in a fresh kernel, saving a copy under ignored outputs/."""
from pathlib import Path
import argparse,json,os,sys
from datetime import datetime,timezone
root=Path(__file__).resolve().parent
parser=argparse.ArgumentParser()
parser.add_argument('--smoke',action='store_true',help='Use two questions and all six adapters instead of the default full run')
args=parser.parse_args()
output=root/'outputs'/('notebook_check_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S'))
output.mkdir(parents=True)
kernel=output/'kernels/share/jupyter/kernels/validation-check'
kernel.mkdir(parents=True)
(kernel/'kernel.json').write_text(json.dumps(dict(argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}'],display_name='Validation check',language='python')))
os.environ['JUPYTER_PATH']=str(output/'kernels/share/jupyter')
os.environ['JUPYTER_RUNTIME_DIR']=str(output/'jupyter-runtime')
os.environ['IPYTHONDIR']=str(output/'ipython')
import nbformat
from nbclient import NotebookClient
book=nbformat.read(root/'Validate_Models.ipynb',as_version=4)
if args.smoke:
    for cell in book.cells:
        if cell.cell_type=='code' and cell.source.startswith('MODEL_KEYS ='):
            cell.source=cell.source.replace("MODEL_KEYS = ['GRPO_R1']","MODEL_KEYS = list(catalog['models'])").replace('MAX_SAMPLES = None','MAX_SAMPLES = 2')
for index, cell in enumerate(book.cells):
    if cell.cell_type == 'code': compile(cell.source, f'cell-{index}', 'exec')
client=NotebookClient(book,timeout=1800,kernel_name='validation-check',resources={'metadata':{'path':str(root)}})
client.execute()
nbformat.write(book,output/'executed.ipynb')
print('PASS: fresh-kernel notebook execution:',output/'executed.ipynb',flush=True)
