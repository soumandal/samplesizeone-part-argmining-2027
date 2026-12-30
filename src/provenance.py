"""Guard: training data builders/trainers call check_paths() on every data path they read."""
import os
FORBIDDEN = ('data/eval', 'data/old_format', 'data/external_varied', 'data/synth', 'ICAIL_results', 'PART-main', 'ParameterizedArgumentationBasedReasoningTasks')
def check_paths(*paths):
    for p in paths:
        q = os.path.normpath(str(p)).replace(os.sep, '/')
        assert not any(f in q for f in FORBIDDEN), f'provenance violation: {p} is eval-only / third-party, never train on it'
