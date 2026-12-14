"""Extract only the frozen DualLoop time model used by the manuscript."""
from pathlib import Path
import torch
import hashlib
here=Path(__file__).resolve().parent
file=here/'time_inputs/dl_t.pt'
file.parent.mkdir(exist_ok=True)
data=torch.load(here.parent/'realistic_3d/results/realistic_3d_checkpoints.pt',map_location='cpu',weights_only=True)
torch.save(data['dl_t'],file)
print(file.name,file.stat().st_size,hashlib.sha256(file.read_bytes()).hexdigest())
