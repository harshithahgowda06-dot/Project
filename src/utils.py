import json
from pathlib import Path




def save_classes(class_names, out_path):
out_path = Path(out_path)
out_path.parent.mkdir(parents=True, exist_ok=True)
json.dump(class_names, open(out_path, "w"))




def load_classes(path):
path = Path(path)
if not path.exists():
return None
return json.load(open(path))