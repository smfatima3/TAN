"""Reproduce two original implementation faults and audit the evaluation denominator offline."""
import json
from pathlib import Path
import sys

import torch

repo = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(repo / 'legacy' / 'submission'))
from streamlined_topoformer import SimplifiedTopologyExtractor

torch.manual_seed(3)
model = SimplifiedTopologyExtractor(embed_dim=16, k_neighbors=4).eval()
x = torch.randn(2, 8, 16, requires_grad=True)
out = model(x)
expected = model.topology_encoder(x[:, :, :8])
out[0, 0].sum().backward()
report = {
    "max_difference_from_query_only": (out - expected).abs().max().item(),
    "max_gradient_to_other_tokens": x.grad[0, 1:].abs().max().item(),
    "projection_gradient_missing": model.topology_proj.weight.grad is None,
}
assert report["max_difference_from_query_only"] < 1e-6
assert report["max_gradient_to_other_tokens"] == 0.0
assert report["projection_gradient_missing"]
# Reproduce the contraction alone without loading any historical checkpoint.
codes = torch.randn(1, 512, 1, 64).sign()
try:
    torch.einsum("bqhk,bkhk->bhqk", codes, codes)
except RuntimeError as error:
    report["LEDGAR_contraction_error"] = str(error)
else:
    raise AssertionError("Expected the legacy hash contraction to reject 512 vs 64")
report["fixed_shape_still_quadratic"] = list(torch.einsum("bqhd,bthd->bhqt", codes, codes).shape)

# Infer the denominator independently of the original scoring labels.
source = json.loads((repo / 'legacy' / 'observations.json').read_text(encoding='utf8'))
scores = source['observations']['goemotions_final_results']['TAN']
data = json.loads((repo / 'results' / 'svm-goemotions.json').read_text(encoding='utf8'))
splits = data['source']['splits']
implied = int(scores['total_predictions']) / scores['avg_predictions_per_sample']
if abs(implied - splits['train']['rows']) > 1e-6 or implied == splits['test']['rows']:
    raise ValueError("Recheck the saved evaluation denominator")
report['implied_examples'] = implied
report['public_train_size'] = splits['train']['rows']
report['public_test_size'] = splits['test']['rows']
report['exact_matches_if_test'] = scores['subset_accuracy'] * splits['test']['rows']
report['exact_matches_if_train'] = scores['subset_accuracy'] * splits['train']['rows']
report['implied_ground_truth_positives'] = int(scores['total_predictions']) * scores['precision_micro'] / scores['recall_micro']
print(json.dumps(report, indent=2))
