"""Read-only accessors for EACA_Onion artifacts.

Reads by absolute path from the old repo; never writes there, never adds it to
sys.path. See MODEGATE_P0_CLAUDE_CODE_HANDOFF.md §2.2-2.3 and PROVENANCE.md.
"""
import os
import pickle

# Folder holding the Music4All-Onion splits (see docs/DATA.md). Override with EACA_ONION_ROOT.
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OLD_REPO = os.environ.get('EACA_ONION_ROOT', os.path.join(_REPO_ROOT, 'external', 'EACA_Onion'))
DATA_DIR = os.path.join(OLD_REPO, 'datasets', 'data', 'M4AOnion')
LOG_DIR = os.path.join(OLD_REPO, 'log')


def load_split(name):
    """name in {'train', 'val', 'test'}. Returns list of dicts:
    {'audio_seq': int64[50], 'context_emotion': float32[2], 'target': int64[1]}."""
    with open(os.path.join(DATA_DIR, f'{name}.pkl'), 'rb') as f:
        return pickle.load(f)


def load_meta():
    """{'n_items', 'item2id', 'ctx_mean', 'ctx_std', 'lam'}."""
    with open(os.path.join(DATA_DIR, 'meta.pkl'), 'rb') as f:
        return pickle.load(f)


def load_predictions(name):
    """name e.g. 'sasrec', 'bert4rec', 'popularity', 'sasrec_seed13'.
    Returns {'predictions': int64[N,100], 'targets': int64[N,1], 'fusion_mode', 'dataset', ...}."""
    path = os.path.join(LOG_DIR, f'm4a_onion_{name}_predictions.pkl')
    with open(path, 'rb') as f:
        return pickle.load(f)


def predictions_path_exists(name):
    return os.path.exists(os.path.join(LOG_DIR, f'm4a_onion_{name}_predictions.pkl'))
