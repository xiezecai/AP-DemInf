"""Use the upstream RLDS conversion with an explicitly state-only schema."""
import argparse
import ast
from pathlib import Path
import tensorflow as tf
tf.config.set_visible_devices([], 'GPU')
import tensorflow_datasets as tfds
tfds.core.utils.gcs_utils._is_gcs_disabled = True

class StateOnly(ast.NodeTransformer):
    def visit_Constant(self, node):
        if node.value == 'image.hdf5':
            return ast.copy_location(ast.Constant('low_dim.hdf5'), node)
        return node

    def visit_ImportFrom(self, node):
        if node.module == 'openx.envs.robomimic':
            return ast.parse('OBJECT_STATE_SIZE = 44').body[0]
        return node

    def visit_Dict(self, node):
        pairs = [(k, v) for k, v in zip(node.keys, node.values)
                 if not isinstance(k, ast.Constant) or k.value not in ('agent_image', 'wrist_image')]
        node.keys, node.values = [k for k, _ in pairs], [v for _, v in pairs]
        return self.generic_visit(node)

    def visit_Call(self, node):
        node.keywords = [k for k in node.keywords if k.arg not in ('agent_image', 'wrist_image')]
        return self.generic_visit(node)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', choices=['can', 'square'], required=True)
    parser.add_argument('--root', default='DIdata')
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[1] / 'rlds/robomimic/robomimic_dataset_builder.py'
    tree = ast.fix_missing_locations(StateOnly().visit(ast.parse(source.read_text())))
    scope = {'__name__': 'rlds.robomimic.robomimic_dataset_builder'}
    exec(compile(tree, str(source), 'exec'), scope)
    scope['RoboMimic'].code_path = source
    builder = scope['RoboMimic'](data_dir=str(Path(args.root) / 'rlds_state' / args.task / 'mh'))
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(
        manual_dir=str(Path(args.root) / args.task / 'mh')))
    print(builder.info)
