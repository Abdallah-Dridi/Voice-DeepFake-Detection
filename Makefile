PY ?= .venv/bin/python
export OPENBLAS_NUM_THREADS = 1
export OMP_NUM_THREADS = 1
export MKL_NUM_THREADS = 1

.PHONY: notebooks prepare train evaluate reproduce
notebooks:
	$(PY) -m voice.execute_notebooks
prepare:
	$(PY) -m voice.prepare
train:
	$(PY) -m voice.experiment
evaluate:
	$(PY) -m voice.evaluate
reproduce: train
	$(PY) -m voice.evaluate --refit
	$(PY) -m voice.verify_refit
