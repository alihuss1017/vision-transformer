import yaml

def load_config(path):
    with open(path, 'rb') as fname:
        return yaml.safe_load(fname)
    
cfg = load_config('config.yml')