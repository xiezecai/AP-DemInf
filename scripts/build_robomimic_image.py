"""Run the original image converter without importing simulation dependencies."""
import ast
from pathlib import Path
import argparse
import tensorflow as tf
import tensorflow_datasets as tfds

tf.config.set_visible_devices([], 'GPU')
tfds.core.utils.gcs_utils._is_gcs_disabled = True

class OfflineImports(ast.NodeTransformer):
    def visit_ImportFrom(self, node):
        if node.module == 'openx.envs.robomimic':
            return ast.parse('OBJECT_STATE_SIZE = 44').body[0]
        return node

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['can', 'square'], required=True)
    args = parser.parse_args()
    root = Path('DIdata')
    source = Path(__file__).resolve().parents[1] / 'rlds/robomimic/robomimic_dataset_builder.py'
    tree = ast.fix_missing_locations(OfflineImports().visit(ast.parse(source.read_text())))
    scope = {'__name__': 'rlds.robomimic.robomimic_dataset_builder'}
    exec(compile(tree, str(source), 'exec'), scope)
    scope['RoboMimic'].code_path = source
    builder = scope['RoboMimic'](data_dir=str(root / 'rlds_image' / args.task / 'mh'))
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(
        manual_dir=str(root / args.task / 'mh')))
    print(builder.info)
