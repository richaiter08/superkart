.PHONY: install register prepare train test deploy all

install:
	python -m pip install -r requirements-dev.txt

register:
	python -m src.register_data

prepare:
	python -m src.prepare_data

train:
	python -m src.train_model

test:
	pytest -q

deploy:
	python -m src.deploy_space

all: register prepare train test deploy
