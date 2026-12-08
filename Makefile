# Targets are added as the pipeline grows; every target listed here works.
.PHONY: reproduce setup data data-external parse-external test lint dev-baseline verifier-ladder dev-thresholds rehearsal eval submission

reproduce:  ## one command: environment, CMU data, both delivered scores.csv files, checked against the committed ones
	uv sync
	uv run python -m keystroke.data.download cmu
	uv run python reproduce.py

setup:  ## create the locked environment
	uv sync

data:  ## download the CMU benchmark file and verify its published MD5
	uv run python -m keystroke.data.download cmu

data-external:  ## download Aalto 136M (1.6 GB) and CA-159 (decision 005) and verify their checksums
	uv run python -m keystroke.data.download aalto ca159

parse-external:  ## parse CA-159 and 20,000 seeded Aalto participants; write data card statistics
	uv run python scripts/parse_external.py ca159
	uv run python scripts/parse_external.py aalto --n-users 20000
	uv run python scripts/data_card_stats.py

test:  ## run the test suite
	uv run pytest -q

lint:  ## static checks
	uv run ruff check .
	uv run ruff format --check .

dev-baseline:  ## score the baseline on the 10 development folds and log it
	uv run python scripts/dev_baseline.py

verifier-ladder:  ## Phase 3 verifier ladder on the 10 development folds (decision 018); resumes
	uv run python scripts/verifier_ladder.py

dev-thresholds:  ## operating thresholds for the chosen verifier from the development folds
	uv run python scripts/dev_thresholds.py

rehearsal:  ## dress rehearsal of the evaluation run on development fold 0 (draft freeze record)
	uv run python scripts/evaluate_final.py rehearsal --fold 0

eval:  ## the one evaluation run; refuses unless the freeze record is committed and tagged
	uv run python scripts/evaluate_final.py eval

submission:  ## build the submission zip from HEAD
	git archive --format=zip --output=keystroke-verifier-submission.zip HEAD
