import os
import yaml


def load_config(filename):
    """
    Load config options from yaml
    """
    
    config_dir = os.path.dirname(__file__)
    config_path = os.path.join(config_dir, f'{filename}.yaml')

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config
