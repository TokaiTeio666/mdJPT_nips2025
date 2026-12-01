# Reproduce the full study. Requires Python 3.11 + CUDA PyTorch.
PY := ./.venv/Scripts/python.exe

.PHONY: all data prepare ssl multiclass downstream improve assets report verify test clean
all: data prepare ssl multiclass downstream improve assets report verify

data:
	$(PY) scripts/download_data.py

prepare:
	$(PY) scripts/prepare_data.py
	$(PY) scripts/make_phenotypes.py

ssl:
	$(PY) scripts/run_ssl.py --name ssl_align
	$(PY) scripts/run_ssl.py --name ssl_mae --overrides '{"w_cl":0,"w_coral":0}'
	$(PY) scripts/run_ssl.py --name ssl_cl --overrides '{"w_mae":0,"w_cl":1.0,"w_coral":0}'
	$(PY) scripts/run_ssl.py --name ssl_noalign --overrides '{"w_coral":0}'
	$(PY) scripts/run_ssl.py --name ssl_shuffle --overrides '{"shuffle_windows":true}'

downstream:
	bash run_downstream_matrix.sh
	bash run_state_suite.sh

multiclass:
	$(PY) scripts/run_multiclass.py
	$(PY) scripts/make_multiclass_assets.py

improve:
	$(PY) scripts/cache_ssl_features.py --runs ssl_align,ssl_noalign,ssl_mae,ssl_cl --seeds 0 --blocks eo,ec,all
	$(PY) scripts/run_improved.py

correct:
	$(PY) scripts/apply_event_correction.py
	$(PY) scripts/run_ssl.py --config configs/base_corrected.yaml --name ssl_noalign_corr --seed 0 --overrides '{"w_coral":0}'
	$(PY) scripts/cache_ssl_features.py --config configs/base_corrected.yaml --runs ssl_noalign_corr --seeds 0 --blocks eo
	$(PY) scripts/eval_corrected.py --run ssl_noalign_corr --seed 0

assets:
	$(PY) scripts/replicate_literature.py
	$(PY) scripts/eval_block_probe.py
	$(PY) scripts/make_report_assets.py
	$(PY) scripts/make_improved_assets.py
	$(PY) scripts/stats_tables.py
	$(PY) scripts/summarize_results.py

report:
	$(PY) scripts/build_report.py

verify:
	$(PY) scripts/verify_report_numbers.py
	$(PY) -m pytest tests -q

test:
	$(PY) -m pytest tests -q
