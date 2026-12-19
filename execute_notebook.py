"""Execute code cells in-place without requiring nbconvert/nbclient."""

from contextlib import redirect_stderr, redirect_stdout
import base64
import io
import json
import os
from pathlib import Path
import traceback


os.environ.setdefault("MPLBACKEND", "Agg")
path = Path("assignment_module_one.ipynb")
notebook = json.loads(path.read_text(encoding="utf-8"))
# Validate all cells before a potentially lengthy image-processing run.
for cell_number, cell in enumerate(notebook['cells'], 1):
    if cell['cell_type'] == 'code':
        compile(''.join(cell['source']), f'cell-{cell_number}', 'exec')
namespace = {"__name__": "__main__"}
execution_count = 0
for cell_number, cell in enumerate(notebook["cells"], 1):
    if cell["cell_type"] != "code":
        continue
    execution_count += 1
    source = "".join(cell["source"])
    output = io.StringIO()
    error = None
    figure_outputs = []
    try:
        with redirect_stdout(output), redirect_stderr(output):
            # Embed figures as real notebook outputs rather than dropping them
            # under the non-interactive Agg backend.
            if 'plt' in namespace:
                def capture_show(*args, **kwargs):
                    from matplotlib._pylab_helpers import Gcf
                    for manager in Gcf.get_all_fig_managers():
                        buffer = io.BytesIO()
                        manager.canvas.figure.savefig(buffer, format='png', bbox_inches='tight')
                        figure_outputs.append({
                            'output_type': 'display_data', 'metadata': {},
                            'data': {'image/png': base64.b64encode(buffer.getvalue()).decode('ascii')},
                        })
                    namespace['plt'].close('all')
                namespace['plt'].show = capture_show
            exec(compile(source, f"cell-{cell_number}", "exec"), namespace)
    except Exception as exception:  # preserve a notebook-style traceback
        error = exception
        trace = traceback.format_exc().splitlines()
    outputs = []
    text = output.getvalue()
    if text:
        outputs.append({"name": "stdout", "output_type": "stream",
                        "text": text.splitlines(True)})
    if error is not None:
        outputs.append({
            "ename": type(error).__name__, "evalue": str(error),
            "output_type": "error", "traceback": trace,
        })
    outputs.extend(figure_outputs)
    cell["execution_count"] = execution_count
    cell["outputs"] = outputs
    print(f'Completed cell {cell_number}', flush=True)
    if error is not None:
        path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                        encoding="utf-8")
        raise error
path.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + "\n",
                encoding="utf-8")
print(f"Executed {execution_count} code cells in {path}")
